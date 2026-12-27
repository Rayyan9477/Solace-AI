"""MVP-091 (supporting): every page attempt and acknowledgement leaves an id-only audit row."""
from __future__ import annotations

import asyncio
import inspect
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FakeNotifier, FakeRoster, FixedClock, care_team, clinician, crisis_signal, make_pager
from solace_events.consumer import EventConsumer
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api
from src.domain import crisis_paging, recipients
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

C1, C2 = clinician("clin-c1@test.invalid"), clinician("clin-c2@test.invalid")
C3 = clinician("clin-c3@test.invalid", backup=True)
FALLBACK = "fallback-oncall@test.invalid"
CLINICIAN = uuid4()
ALERTS = "/api/v1/notifications/crisis-alerts"
SENT, FAILED = AuditEventType.CRISIS_ALERT_SENT, AuditEventType.CRISIS_ALERT_FAILED


def _recorder(monkeypatch, module):
    calls = []
    async def fake_audit(event_type, **kw):
        calls.append((event_type, kw))
    monkeypatch.setattr(module, "audit", fake_audit)
    return calls


def _setup(*, on_call=(C1,), care_teams=None, **notifier):
    clock, notifier = FixedClock(), FakeNotifier(**notifier)
    pager, episodes, deliveries = make_pager(roster=FakeRoster(on_call=on_call, care_teams=care_teams), notifier=notifier,
                                             clock=clock)
    return SimpleNamespace(pager=pager, episodes=episodes, deliveries=deliveries, notifier=notifier, clock=clock)


def _rows(calls) -> list[tuple]:
    return [(event_type, kw["outcome"], kw["details"]["role"], kw["details"]["attempt"]) for event_type, kw in calls]


# --- Pages ----------------------------------------------------------------------------------------------------------------


async def test_mvp_091_page_attempts_are_audited_without_addresses(monkeypatch) -> None:
    calls = _recorder(monkeypatch, crisis_paging)
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=FakeNotifier(), clock=FixedClock())
    user = uuid4()
    outcome = await pager.handle_detection(crisis_signal(user))
    [(event_type, kw)] = calls
    assert (event_type, kw["outcome"], kw["resource_type"], kw["resource_id"], kw["subject_user_id"]) == (
        AuditEventType.CRISIS_ALERT_SENT, AuditOutcome.SUCCESS, "crisis_alert", str(outcome.alert_id), str(user))
    assert (kw["actor_type"], kw["actor_id"], kw["action"]) == ("service", "notification-service", "page")
    assert kw["details"] == {"channel": "email", "role": "on_call", "level": "CRITICAL", "attempt": 1}
    assert "test.invalid" not in repr(calls)


async def test_the_details_of_a_page_pass_the_allow_list_unchanged(monkeypatch) -> None:
    calls = _recorder(monkeypatch, crisis_paging)
    await _setup().pager.handle_detection(crisis_signal(uuid4()))
    [(_, kw)] = calls
    with capture_logs() as logs:
        assert audit_runtime.sanitize_details(kw["details"]) == kw["details"]
    assert logs == []


async def test_a_row_holds_neither_the_recipient_hash_nor_the_link(monkeypatch) -> None:
    calls, tokens, hashes = _recorder(monkeypatch, crisis_paging), [], []
    s = _setup()
    issue = s.episodes.issue_ack_token

    async def remembered(alert_id, *, recipient_hash, **kw):
        tokens.append(await issue(alert_id, recipient_hash=recipient_hash, **kw))
        hashes.append(recipient_hash)
        return tokens[-1]

    monkeypatch.setattr(s.episodes, "issue_ack_token", remembered)
    await s.pager.handle_detection(crisis_signal(uuid4()))
    assert len(tokens) == len(calls) == 1
    assert not [secret for secret in (*tokens, *hashes, str(C1.user_id), C1.display_name) if secret in repr(calls)]


async def test_mvp_091_failed_attempts_are_audited_as_failures(monkeypatch) -> None:
    calls = _recorder(monkeypatch, crisis_paging)
    await _setup(reject={C1.email}).pager.handle_detection(crisis_signal(uuid4()))
    assert _rows(calls) == [(FAILED, AuditOutcome.FAILURE, "on_call", 1), (SENT, AuditOutcome.SUCCESS, "fallback", 1)]


async def test_every_recipient_of_a_tier_has_a_row(monkeypatch) -> None:
    calls, user = _recorder(monkeypatch, crisis_paging), uuid4()
    s = _setup(care_teams={user: care_team(user, C1, C2)}, on_call=(), reject={C2.email})
    await s.pager.handle_detection(crisis_signal(user, "HIGH"))
    assert sorted(_rows(calls)) == sorted([(SENT, AuditOutcome.SUCCESS, "care_team", 1),
                                           (FAILED, AuditOutcome.FAILURE, "care_team", 1)])
    assert {kw["details"]["level"] for _, kw in calls} == {"HIGH"}


async def test_a_repage_is_a_page_with_its_own_number(monkeypatch) -> None:
    calls, s = _recorder(monkeypatch, crisis_paging), _setup(on_call=(C1, C3))
    await s.pager.handle_detection(crisis_signal(uuid4()))
    calls.clear()
    s.clock.advance(900)
    assert await s.pager.repage_due() == 1
    assert sorted(_rows(calls)) == [(SENT, AuditOutcome.SUCCESS, "backup", 2), (SENT, AuditOutcome.SUCCESS, "fallback", 2)]
    assert {kw["action"] for _, kw in calls} == {"page"}
    assert {frozenset(kw["details"]) for _, kw in calls} == {frozenset({"channel", "role", "level", "attempt"})}


async def test_a_recipient_who_already_has_the_page_gets_no_second_row(monkeypatch) -> None:
    calls = _recorder(monkeypatch, crisis_paging)
    s = _setup(reject={C1.email})
    await s.pager.handle_detection(crisis_signal(uuid4()))       # the fallback mailbox has it
    calls.clear()
    s.clock.advance(15)
    assert await s.pager.retry_pending_pages() == 0
    assert _rows(calls) == [(FAILED, AuditOutcome.FAILURE, "on_call", 1)]


async def test_an_sms_attempt_has_its_own_row_on_the_same_waiting_budget(monkeypatch) -> None:
    calls, allowed = _recorder(monkeypatch, crisis_paging), []
    phone = "+15555550100"
    s = _setup(on_call=(clinician(C1.email, phone=phone),), reject={C1.email}, sms_enabled=True)
    write = s.pager._write_audit_row

    async def seen(row, *, may_wait):
        allowed.append(may_wait)
        await write(row, may_wait=may_wait)

    monkeypatch.setattr(s.pager, "_write_audit_row", seen)
    await s.pager.handle_detection(crisis_signal(uuid4()))
    await s.pager.end_texts()                                    # the detection does not wait for its SMS
    rows = [(event_type, kw["outcome"], kw["details"]) for event_type, kw in calls if kw["details"]["channel"] == "sms"]
    assert rows == [(SENT, AuditOutcome.SUCCESS, {"channel": "sms", "role": "on_call", "level": "CRITICAL", "attempt": 1})]
    assert len(calls) == len(allowed) == 3 and all(allowed)       # the mail, its SMS and the fallback mailbox
    assert phone not in repr(calls)
    calls.clear()
    s.clock.advance(15)
    await s.pager.retry_pending_pages()                          # the provider has the SMS: no attempt, no row
    await s.pager.end_texts()
    assert [kw["details"]["channel"] for _, kw in calls] == ["email"]


async def test_an_update_is_not_a_page_and_has_no_row(monkeypatch) -> None:
    calls, s, user = _recorder(monkeypatch, crisis_paging), _setup(), uuid4()
    outcome = await s.pager.handle_detection(crisis_signal(user))
    await s.episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=s.clock())
    calls.clear()
    s.clock.advance(1)
    await s.pager.handle_detection(crisis_signal(user))
    assert len(s.notifier.to(C1.email)) == 2 and calls == []


@pytest.mark.parametrize("broken", ["claim", "issue_ack_token", "render", "deliver_one"])
async def test_an_attempt_that_breaks_before_an_answer_is_a_failure(monkeypatch, broken: str) -> None:
    calls, s = _recorder(monkeypatch, crisis_paging), _setup()
    owner = {"claim": s.deliveries, "issue_ack_token": s.episodes}.get(broken, s.notifier)

    def fails(*args, **kw):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(owner, broken, fails)
    with pytest.raises(RuntimeError, match="synthetic"):
        await s.pager.handle_detection(crisis_signal(uuid4()))
    assert _rows(calls) == [(FAILED, AuditOutcome.FAILURE, "on_call", 1), (FAILED, AuditOutcome.FAILURE, "fallback", 1)]


async def test_a_page_whose_record_failed_is_still_audited_as_sent(monkeypatch) -> None:
    calls, s = _recorder(monkeypatch, crisis_paging), _setup()

    async def fails(*args, **kw):
        assert calls == []                                       # the record comes first: it stops a second mail
        raise RuntimeError("synthetic")

    monkeypatch.setattr(s.deliveries, "record_attempt", fails)
    with pytest.raises(RuntimeError, match="synthetic"):
        await s.pager.handle_detection(crisis_signal(uuid4()))
    assert _rows(calls)[0] == (SENT, AuditOutcome.SUCCESS, "on_call", 1)


async def test_a_page_cut_off_by_the_consumer_is_audited_without_a_wait(monkeypatch) -> None:
    calls, s, hold = _recorder(monkeypatch, crisis_paging), _setup(hang={C1.email}), asyncio.Event()
    record = crisis_paging.audit

    async def slow(event_type, **kw):
        await record(event_type, **kw)
        await asyncio.wait_for(hold.wait(), 3)                   # a caller that waits for this fails, not hangs

    monkeypatch.setattr(crisis_paging, "audit", slow)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(s.pager.handle_detection(crisis_signal(uuid4())), 0.05)
    assert time.monotonic() - started < 0.5
    hold.set()
    assert _rows(calls) == [(FAILED, AuditOutcome.FAILURE, "on_call", 1)]


async def test_an_audit_that_hangs_delays_the_second_tier_by_one_second_at_most_and_still_ends(monkeypatch) -> None:
    release, written, s = asyncio.Event(), [], _setup(reject={C1.email})

    async def hangs(event_type, **kw):
        await release.wait()
        written.append((event_type, kw))

    monkeypatch.setattr(crisis_paging, "audit", hangs)
    started = time.monotonic()
    outcome = await asyncio.wait_for(s.pager.handle_detection(crisis_signal(uuid4())), 10)
    assert outcome.fallback_delivered and time.monotonic() - started < 2.8   # two tiers, one second each
    release.set()
    await asyncio.sleep(0.05)
    assert _rows(written) == [(FAILED, AuditOutcome.FAILURE, "on_call", 1), (SENT, AuditOutcome.SUCCESS, "fallback", 1)]


def test_the_worst_case_with_a_hanging_audit_stays_under_the_consumers_handler_timeout() -> None:
    bound = inspect.signature(EventConsumer.__init__).parameters["handler_timeout_seconds"].default
    attempt = crisis_paging.CRISIS_DELIVERY_TIMEOUT_SECONDS + 0.5                 # deliver_one's outer bound
    attempt += crisis_paging.AUDIT_WAIT_SECONDS                                   # and the row after it
    assert recipients.ROSTER_LOOKUP_TIMEOUT_SECONDS + 2 * attempt <= bound - 5    # five seconds are left for the database


async def _twenty_episodes(s) -> None:
    for _ in range(20):
        await s.pager.handle_detection(crisis_signal(uuid4()))


async def _sweep_pending_pages() -> tuple:
    s = _setup(reject={C1.email, FALLBACK})
    await _twenty_episodes(s)
    s.clock.advance(15)
    return s.pager.retry_pending_pages, 40                       # two tiers each


async def _sweep_repages() -> tuple:
    s = _setup(on_call=(C1, C3))
    await _twenty_episodes(s)
    s.clock.advance(900)
    return s.pager.repage_due, 40                                # a backup and the fallback mailbox each


async def _burst_of_detections() -> tuple:
    s = _setup()
    return lambda: _twenty_episodes(s), 20                       # the consumer handles them one after the other


@pytest.mark.parametrize("answer_after", [0.6, 4.0], ids=["slow", "hangs"])
@pytest.mark.parametrize("queue", [_sweep_pending_pages, _sweep_repages, _burst_of_detections])
async def test_the_waits_for_the_audit_do_not_add_up_over_a_queue_of_pages(monkeypatch, queue, answer_after: float) -> None:
    _recorder(monkeypatch, crisis_paging)
    run, rows = await queue()
    written = []

    async def late(event_type, **kw):
        await asyncio.sleep(answer_after)
        written.append(kw["resource_id"])

    monkeypatch.setattr(crisis_paging, "audit", late)
    started = time.monotonic()
    await run()
    assert time.monotonic() - started < 2.5                      # one second for the whole queue, not for each page
    async with asyncio.timeout(answer_after + 5):
        while len(written) < rows:                               # and no row is dropped for it
            await asyncio.sleep(0.05)
    assert len(written) == rows and len(set(written)) == 20


@pytest.mark.parametrize(("takes", "waits"), [(60.0, [1.0, 0.0, 0.0, 0.0]), (0.4, [1.0, 0.6, 0.2, 0.0])])
async def test_the_wait_for_the_audit_comes_back_after_a_while(monkeypatch, takes: float, waits: list[float]) -> None:
    s, now, allowed = _setup(), [1000.0], []

    async def waited(row, *, seconds):
        row.close()
        allowed.append(round(seconds, 6))
        now[0] += min(seconds, takes)

    monkeypatch.setattr(crisis_paging, "bounded", waited)
    monkeypatch.setattr(crisis_paging, "time", SimpleNamespace(monotonic=lambda: now[0]))
    for _ in range(2):
        for _ in waits:
            await s.pager.handle_detection(crisis_signal(uuid4()))
        now[0] += 15
    assert allowed == waits * 2


async def test_an_audit_that_raises_does_not_fail_the_page(monkeypatch) -> None:
    async def fails(*args, **kw):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(crisis_paging, "audit", fails)
    s = _setup()
    outcome = await s.pager.handle_detection(crisis_signal(uuid4()))
    assert (outcome.clinician_deliveries, (await s.episodes.get(outcome.alert_id)).page_count) == (1, 1)
    assert s.notifier.attempts == [C1.email]


# --- Acknowledge and resolve ----------------------------------------------------------------------------------------------


@pytest.fixture
def harness(monkeypatch):
    clock, repo = FixedClock(), InMemoryCrisisAlertRepository()
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(CLINICIAN), token_type=TokenType.ACCESS, roles=["clinician"], permissions=[], mfa=True)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    return SimpleNamespace(repo=repo, clock=clock, client=client, calls=_recorder(monkeypatch, api))


async def _link(h, ep) -> str:
    token = await h.repo.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=h.clock(), ttl_seconds=86_400)
    return f"{ALERTS}/ack/{token}"


async def test_mvp_091_link_acknowledgement_is_audited(harness) -> None:
    ep = await contract.open_episode(harness.repo, harness.clock)
    path = await _link(harness, ep)
    for _ in range(2):                                           # the second click finds it acknowledged
        assert (await harness.client.post(path)).status_code == 200
    [(event_type, kw)] = harness.calls
    assert (event_type, kw["actor_type"], kw["actor_id"], kw["resource_id"]) == (
        AuditEventType.CRISIS_ALERT_ACKNOWLEDGED, "system", "ack_link", str(ep.alert_id))
    assert (kw["action"], kw["outcome"], kw["resource_type"], kw["subject_user_id"]) == (
        "acknowledge", AuditOutcome.SUCCESS, "crisis_alert", str(ep.user_id))
    assert path.rsplit("/", 1)[1] not in repr(harness.calls)


async def test_a_refused_unknown_or_expired_link_has_no_row(harness) -> None:
    ep = await contract.open_episode(harness.repo, harness.clock, level="HIGH")
    path = await _link(harness, ep)
    assert (await harness.client.get(path)).status_code == 200                                      # only looked at
    assert (await harness.client.post(f"{ALERTS}/ack/{'x' * 43}")).status_code == 404
    await contract.raise_level(harness.repo, harness.clock, ep)
    assert (await harness.client.post(path, data={"level": "HIGH"})).status_code == 409             # confirmed too low
    harness.clock.advance(86_401)
    assert (await harness.client.post(path)).status_code == 404
    assert harness.calls == []


async def test_a_clinician_acknowledges_and_resolves_with_one_row_each(harness) -> None:
    ep = await contract.open_episode(harness.repo, harness.clock)
    for step in ("acknowledge", "resolve"):
        for _ in range(2):                                       # a repeated request changes nothing
            assert (await harness.client.post(f"{ALERTS}/{ep.alert_id}/{step}")).status_code == 200
    assert (await harness.client.post(f"{ALERTS}/{ep.alert_id}/acknowledge")).status_code == 409    # resolved
    # The repeated acknowledgement names the patient again, which is a read (WS-13.F5).
    assert [kw["action"] for event_type, kw in harness.calls if event_type is AuditEventType.PHI_READ] == [
        "acknowledge_repeat"]
    assert [call for call in harness.calls if call[0] is not AuditEventType.PHI_READ] == [(AuditEventType.CRISIS_ALERT_ACKNOWLEDGED, {
        "actor_id": str(CLINICIAN), "actor_type": "user", "action": action, "outcome": AuditOutcome.SUCCESS,
        "resource_type": "crisis_alert", "resource_id": str(ep.alert_id), "subject_user_id": str(ep.user_id),
    }) for action in ("acknowledge", "resolve")]


@pytest.mark.parametrize("step", ["acknowledge", "resolve"])
async def test_an_unknown_alert_has_no_row(harness, step: str) -> None:
    assert (await harness.client.post(f"{ALERTS}/{uuid4()}/{step}")).status_code == 404
    assert harness.calls == []


@pytest.mark.parametrize("answer", ["fails", "hangs", "is gone"])
@pytest.mark.parametrize("step", ["acknowledge", "resolve"])
async def test_a_failed_lookup_of_the_patient_costs_only_the_subject(monkeypatch, harness, step: str, answer: str) -> None:
    ep = await contract.open_episode(harness.repo, harness.clock)

    async def lookup(alert_id):
        if answer == "fails":
            raise RuntimeError("synthetic text")
        if answer == "hangs":
            await asyncio.sleep(60)

    monkeypatch.setattr(harness.repo, "get", lookup)
    started = time.monotonic()
    with capture_logs() as logs:
        response = await harness.client.post(f"{ALERTS}/{ep.alert_id}/{step}")
    assert response.status_code == 200 and time.monotonic() - started < 2
    await asyncio.sleep(0.1)
    [(_, kw)] = harness.calls
    assert (kw["resource_id"], kw["subject_user_id"], kw["action"]) == (str(ep.alert_id), None, step)
    warned = [line["error_type"] for line in logs if line["event"] == "crisis_alert_audit_subject_unknown"]
    assert warned == {"fails": ["RuntimeError"], "hangs": ["TimeoutError"], "is gone": []}[answer]
    assert "synthetic text" not in repr(logs)


@pytest.mark.parametrize("answer", ["raises", "hangs"])
@pytest.mark.parametrize("step", ["ack/{token}", "{alert_id}/acknowledge", "{alert_id}/resolve"])
async def test_a_broken_audit_never_costs_the_clinician_the_answer(monkeypatch, harness, step: str, answer: str) -> None:
    async def broken(*args, **kw):
        if answer == "raises":
            raise RuntimeError("synthetic")
        await asyncio.sleep(60)

    monkeypatch.setattr(api, "audit", broken)
    ep = await contract.open_episode(harness.repo, harness.clock)
    token = (await _link(harness, ep)).rsplit("/", 1)[1]
    started = time.monotonic()
    response = await harness.client.post(f"{ALERTS}/{step.format(token=token, alert_id=ep.alert_id)}")
    assert response.status_code == 200 and time.monotonic() - started < 2
    assert (await harness.repo.get(ep.alert_id)).status == ("resolved" if step.endswith("resolve") else "acknowledged")


def test_without_solace_security_the_alert_routes_do_not_exist() -> None:
    """``api.py`` has no fallback stubs (MVP-289): nothing is acknowledged that no audit row could record."""
    root = Path(__file__).resolve().parents[3]
    code = (
        "import sys\n"
        f"sys.path[:0] = [{str(root / 'services/notification-service')!r}, {str(root / 'src')!r}]\n"
        "sys.modules['solace_security'] = None\n"
        "try:\n    from src import api\n"
        "except ImportError as exc:\n    print('refused', exc.name.partition('.')[0])\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)  # noqa: S603
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines()[-1] == "refused solace_security"
