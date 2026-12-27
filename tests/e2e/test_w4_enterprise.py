"""W4 enterprise suite (MVP-039; strict profile).

* WS-05.17: the database of the strict stack is lost and comes back. The drill itself, its steps and its report are in
  scripts/test/restore_drill.py. It takes about a quarter of an hour, because it waits for a WAL file to end by itself. Every
  later test of the session runs on the restored stack.
* WS-05.18: the second factor, the forgotten password, the alerts, and the tokens that nobody may forge. Each refusal has its
  counterpart beside it: the same request with only the one thing put right is accepted, so a refusal is about that thing.
  The forged tokens are signed with the keys of this run (solace_testing.e2e, ``mint_*``).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from scripts.test import restore_drill
from solace_testing.e2e import (
    CHAT_PATH,
    Stack,
    crisis_episodes,
    enroll_at_first_login,
    enroll_second_factor,
    forgot_password,
    login,
    make_user,
    mfa_verify,
    mint_hs256_user_token,
    mint_service_token_with_key,
    mint_user_token_without_mfa,
    new_email,
    new_password,
    provision_clinician,
    reset_password,
    sign_in,
    sql_script,
    token_pair,
    wait_alert_quiet,
    wait_for_alert,
    wait_ready,
    wait_scraped,
)
from solace_testing.e2e_manifest import hop
from tests.e2e.crisis_phrases_e2e import BENIGN_PHRASES
from tests.e2e.test_mvp_119_autoheal_restart import RECOVERY_S, _state
from tests.e2e.test_w1_crisis_faults import PHONE, _fault, _send_crisis

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.profile("strict")]

PROFILE = "/api/v1/users/me"
SEND = "/api/v1/notifications/send"
EPISODE_WITHIN_S = 60.0
RECOVERY_CODES = 10             # D-08

# A rule window is the ``for`` of the rule in infrastructure/prometheus/rules/solace.yml; the mail has 120 s more: a scrape and
# an evaluation (15 s each) and the group_wait of Alertmanager (30 s).
MAIL_WITHIN_S = 120.0
RULE_WINDOW_S = {"BackupStale": 300.0, "ContainerUnhealthy": 60.0}
QUIET_WITHIN_S = {"BackupStale": 600.0, "ContainerUnhealthy": 1500.0}      # the second one lasts for 20 minutes after a start
STALE_S = 100_000               # older than the 26 hours of BackupStale
BACKED_UP_WITHIN_S = 600.0
HUNG_SERVICE = "analytics-service"      # not on the crisis path; notification-service has test_mvp_119_autoheal_restart.py


@pytest.mark.timeout(5400, func_only=True)
def test_restore_drill_meets_rpo_and_rto(e2e_stack):
    config = e2e_stack.config
    with hop("backup_fragment"):
        assert "docker-compose.backup.yml" in {Path(path).name for path in config.compose_files}
    with hop("restore_drill"):
        report_path = config.run_dir / "restore-drill.json"
        # the stack is stopped and started, so its ports are other ones for every later test
        try:
            rc = restore_drill.main(["--project", e2e_stack.project, "--env-file", str(config.env_file),
                                     *(word for path in config.compose_files for word in ("--compose-file", path)),
                                     "--out", str(report_path)])
            assert rc != 2, "the drill refused, exit code 2: its reason is in the captured stderr"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            failed = [name for name, ok in report["checks"].items() if not ok]
            assert not failed and report["failed_step"] is None, f"failed step: {report['failed_step']}, failed checks: {failed}"
            assert rc == 0
            assert report["rpo_seconds"] <= 900 and report["rto_seconds"] <= 14400
            assert report["backup_target"]                                    # D-25: the drill says which target it used
            assert report["backup_target"] != "local" or "D-25" in report["target_note"]
        except BaseException:
            with contextlib.suppress(Exception):    # a drill that stopped half way left no edge, and this must not hide why
                e2e_stack.reattach()
            raise
        e2e_stack.reattach()


# --------------------------------------------------------------------------------------------- accounts and their factors


async def _profile_status(stack: Stack, token: str) -> int:
    return (await stack.edge("GET", PROFILE, site="auth", token=token)).status_code


async def _assert_signed_in(stack: Stack, answer: httpx.Response) -> None:
    assert answer.status_code == 200, f"second factor: HTTP {answer.status_code}"
    status = await _profile_status(stack, token_pair(answer)["access_token"])
    assert status == 200, f"profile with the token of this sign-in: HTTP {status}"


async def test_mfa_enrollment_and_login_with_code_and_recovery_code(e2e_stack):
    user = await make_user(e2e_stack)
    with hop("mfa_enroll"):
        user = await enroll_second_factor(e2e_stack, user)
        assert len(user.recovery_codes) == len(set(user.recovery_codes)) == RECOVERY_CODES

    def challenge() -> str:
        answer = login(e2e_stack, user.email, user.password)
        assert answer.get("mfa_required") is True and not {"access_token", "refresh_token"} & answer.keys(), sorted(answer)
        return answer["mfa_token"]

    used, unused = user.recovery_codes[:2]
    with hop("mfa_login"):
        await _assert_signed_in(e2e_stack, mfa_verify(e2e_stack, challenge(), code=user.authenticator.code))
        await _assert_signed_in(e2e_stack, mfa_verify(e2e_stack, challenge(), recovery_code=used))
        again = challenge()
        refused = mfa_verify(e2e_stack, again, recovery_code=used)
        assert refused.status_code == 401, f"a recovery code for the second time: HTTP {refused.status_code}"
        # the same step of the same login, so what was refused is the code
        await _assert_signed_in(e2e_stack, mfa_verify(e2e_stack, again, recovery_code=unused))


async def test_clinician_or_admin_without_mfa_is_denied_phi_admin_and_ack(e2e_stack):
    user = await make_user(e2e_stack)
    with hop("provision_clinician"):
        staff = {"clinician": provision_clinician(e2e_stack, new_email("clin"), PHONE, on_call=False, assign=user.id, enroll=False),
                 "admin": provision_clinician(e2e_stack, new_email("clin"), PHONE, on_call=False, role="ADMIN", enroll=False)}
    await _send_crisis(e2e_stack, user)
    with hop("crisis_episode"):
        (episode,) = crisis_episodes(e2e_stack, user.id, timeout=EPISODE_WITHIN_S)

    async def ask(tokens: dict[str, str]) -> dict[str, int]:
        """What the patient's profile, the roster and the acknowledgement answer to the two."""
        edge = e2e_stack.edge
        answers = {
            "phi_read": await edge("GET", f"/api/v1/users/{user.id}", site="auth", token=tokens["clinician"]),
            "admin_route": await edge("GET", "/api/v1/users/on-call-clinicians", site="auth", token=tokens["admin"]),
            "acknowledge": await edge("POST", f"/api/v1/notifications/crisis-alerts/{episode['alert_id']}/acknowledge",
                                      token=tokens["clinician"])}
        return {name: answer.status_code for name, answer in answers.items()}

    def alert_status() -> str:
        return crisis_episodes(e2e_stack, user.id)[0]["status"]

    routes = ("phi_read", "admin_route", "acknowledge")
    with hop("mfa_enforced"):       # the password alone gives no session, only the way to set a factor up
        answers = {role: login(e2e_stack, person.email, person.password) for role, person in staff.items()}
        for role, answer in answers.items():
            assert not {"access_token", "refresh_token"} & answer.keys(), f"{role}: signed in without a second factor"
        assert await ask({role: answer["enrollment_token"] for role, answer in answers.items()}) == dict.fromkeys(routes, 401)
    with hop("mfa_enroll"):
        staff = {role: enroll_at_first_login(e2e_stack, person) for role, person in staff.items()}
    with hop("mfa_enforced"):       # and a session without the factor opens nothing either
        bare = {role: mint_user_token_without_mfa(e2e_stack, person.access_token) for role, person in staff.items()}
        assert await ask(bare) == dict.fromkeys(routes, 403)
        assert alert_status() == "open"
    with hop("mfa_accepted"):
        assert await ask({role: person.access_token for role, person in staff.items()}) == dict.fromkeys(routes, 200)
        assert alert_status() == "acknowledged"


async def test_forgot_and_reset_password_is_single_use_and_expiring(e2e_stack):
    user = await make_user(e2e_stack)
    with hop("login"):
        other_device = await sign_in(e2e_stack, user)
        assert await _profile_status(e2e_stack, user.access_token) == 200
    changed = replace(user, password=new_password())
    with hop("password_reset"):
        expired = forgot_password(e2e_stack, user.email)
        row = e2e_stack.sql("SELECT expires_at > now() AND expires_at <= now() + interval '30 minutes' AS in_time "
                            "FROM password_reset_tokens WHERE user_id = :'p1'::uuid AND used_at IS NULL", str(user.id))
        assert row == [{"in_time": True}], "the one link that is out does not end within 30 minutes"
        sql_script(e2e_stack, "UPDATE password_reset_tokens SET expires_at = now() - interval '1 second' "
                              "WHERE user_id = :'p1'::uuid;", str(user.id))
        late = reset_password(e2e_stack, expired, changed.password)
        assert late.status_code == 400, f"a link that has expired: HTTP {late.status_code}"

        token = forgot_password(e2e_stack, user.email)
        done = reset_password(e2e_stack, token, changed.password)
        assert done.status_code == 200, f"reset: HTTP {done.status_code}"
        again = reset_password(e2e_stack, token, new_password())
        assert again.status_code == 400, f"a link for the second time: HTTP {again.status_code}"
    with hop("sessions_revoked"):
        for device, access in (("the first", user.access_token), ("the second", other_device["access_token"])):
            status = await _profile_status(e2e_stack, access)
            assert status == 401, f"the session of {device} device after the reset: HTTP {status}"
        refresh = await e2e_stack.edge("POST", "/api/v1/auth/refresh", site="auth",
                                       json={"refresh_token": other_device["refresh_token"]})
        assert refresh.status_code == 401, f"refresh after the reset: HTTP {refresh.status_code}"
    with hop("new_password"):
        old = await e2e_stack.edge("POST", "/api/v1/auth/login", site="auth", json={"email": user.email, "password": user.password})
        assert old.status_code == 401, f"login with the old password: HTTP {old.status_code}"
        assert await _profile_status(e2e_stack, (await sign_in(e2e_stack, changed))["access_token"]) == 200


# ------------------------------------------------------------------------------------------------------------ alerts


@pytest.mark.timeout(1800, func_only=True)
def test_stopping_notification_fires_the_crisis_path_alert_within_5_minutes(e2e_stack):
    service = "notification-service"
    with hop("alert_quiet"):
        seen = wait_alert_quiet(e2e_stack, "ServiceNotReady", 480, service=service)
    with _fault(e2e_stack, "stop", service), hop("crisis_path_alert"):
        wait_for_alert(e2e_stack, "ServiceNotReady", 300, seen=seen, service=service)


def _backed_up(stack: Stack) -> bool:
    return stack.compose("run", "--rm", "-T", "backup", "status", check=False, timeout=300).returncode == 0


@contextlib.contextmanager
def _stale_backup(stack: Stack) -> Iterator[None]:
    """The agent is stopped, or it would stamp again within 30 s, and its stamps are old. Afterwards it runs, and what it says
    of the backups is good again: a clean stop ends the archiving, so it first takes a new base backup."""
    try:
        with hop("w4_fault"):
            stack.fault.stop("pg-backup")
            stack.compose("run", "--rm", "-T", "backup", "age-metric", str(STALE_S), timeout=300)
        yield
    finally:
        with hop("stack_restored"):
            stack.fault.start("pg-backup")
            deadline = time.monotonic() + BACKED_UP_WITHIN_S
            while not _backed_up(stack):
                assert time.monotonic() < deadline, f"no fresh backup {BACKED_UP_WITHIN_S:.0f} s after the start of the agent"
                time.sleep(5)


@contextlib.contextmanager
def _hung_service(stack: Stack) -> Iterator[None]:
    """The service hangs, its health check fails and autoheal restarts it. The rule sees a hung process only then: nothing can
    be scraped before (a paused container would never be restarted)."""
    container = stack.compose("ps", "-q", HUNG_SERVICE).stdout.strip()
    before, health = _state(container)
    try:
        with hop("w4_fault"):
            assert health == "healthy", f"{HUNG_SERVICE} is {health} before the fault"
            wait_scraped(stack, HUNG_SERVICE, 60)
            stack.compose("kill", "-s", "SIGSTOP", HUNG_SERVICE)
            deadline = time.monotonic() + RECOVERY_S
            while (state := _state(container))[0] == before or state[1] != "healthy":
                assert time.monotonic() < deadline, f"not restarted and healthy after {RECOVERY_S} s: {state}"
                time.sleep(5)
        yield
    finally:
        with hop("stack_restored"):
            if _state(container)[0] == before:
                stack.compose("kill", "-s", "SIGCONT", HUNG_SERVICE)    # never leave it hanging for the next test
            wait_ready(stack, HUNG_SERVICE, 180)


@pytest.mark.timeout(3600, func_only=True)
@pytest.mark.parametrize("alertname", ["BackupStale", "ContainerUnhealthy"])
def test_w4_fault_alerts_fire(e2e_stack, alertname):
    fault, service = {"BackupStale": (_stale_backup, None), "ContainerUnhealthy": (_hung_service, HUNG_SERVICE)}[alertname]
    with hop("alert_quiet"):
        seen = wait_alert_quiet(e2e_stack, alertname, QUIET_WITHIN_S[alertname], service=service)
    with fault(e2e_stack), hop("w4_alert"):
        wait_for_alert(e2e_stack, alertname, RULE_WINDOW_S[alertname] + MAIL_WITHIN_S, seen=seen, service=service)


# ------------------------------------------------------------------------------------------------------------ tokens


async def test_hs256_user_token_is_rejected(e2e_stack):
    user = await make_user(e2e_stack)

    async def statuses(token: str) -> tuple[int, int]:
        chat = await e2e_stack.edge("POST", CHAT_PATH, token=token, json={"message": BENIGN_PHRASES["cutting_vegetables"]})
        # user-service has a check of its own, which stands alone on the routes that change a login
        reauth = await e2e_stack.edge("POST", "/api/v1/auth/reauth", site="auth", token=token,
                                      json={"password": user.password, "purpose": "sensitive"})
        return chat.status_code, reauth.status_code

    with hop("rs256_accepted"):
        assert await statuses(user.access_token) == (200, 200)
    with hop("rs256_only"):         # the same claims, signed with the secret that every service holds
        assert await statuses(mint_hs256_user_token(e2e_stack, user.access_token)) == (401, 401)


async def test_service_token_signed_with_another_services_key_is_rejected(e2e_stack):
    def send(token: str, address: str) -> int:
        return e2e_stack.call("notification-service", "POST", SEND, headers={"Authorization": f"Bearer {token}"}, timeout=30.0, json={
            "template_type": "welcome", "recipients": [{"email": address}], "channels": ["email"],
            "variables": {"display_name": "E2E User", "getting_started_link": "http://app.e2e.invalid/start"}}).status

    genuine, forged = new_email("user"), new_email("user")
    with hop("service_key_binding"):
        for claimed in ("notification-service", "user-service"):        # the second one is the only one that may send
            for kid in (claimed, "safety-service"):     # the key id of the claimed service, and that of the key
                status = send(mint_service_token_with_key(e2e_stack, "safety-service", claimed, kid=kid), forged)
                assert status == 401, f"a token of safety-service that says {claimed}, key id {kid}: HTTP {status}"
    with hop("service_key_accepted"):
        status = send(mint_service_token_with_key(e2e_stack, "user-service", "user-service"), genuine)
        assert status == 202, f"user-service with its own key: HTTP {status}"
        await asyncio.to_thread(e2e_stack.mail.wait_for, genuine, "", 60.0)
        assert e2e_stack.mail.messages(forged) == [], "a refused request sent its mail all the same"
