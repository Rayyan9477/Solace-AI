"""W3 exit criterion: secrets reach the containers as files only (MVP-039, MVP-348, MVP-349, IF-22; WS-05.13).

The per-run directory of synthetic values (scripts/test/gen_e2e_env.py) stands in for the render of the strict
secret files; no SOPS file and no age key is used here. Messages name secrets and services, never a value.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time

import pytest

from deploy.env.registry import file_variable, load_registry
from solace_testing.e2e import MVP_SERVICES, ComposeError, make_user, new_email, provision_clinician
from solace_testing.e2e_manifest import hop

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(900, func_only=True)]

SECRET_ROWS = [row for row in load_registry() if row.secret and row.source and not row.retired]
# every container of the stack that reads a secret (weaviate needs the vector profile, which the stack never sets)
READERS = tuple(sorted({s for row in SECRET_ROWS for s in row.services} - {"weaviate"}))
CADDY_VARIABLES = {"DOMAIN", "CADDY_ADMIN_EMAIL", "BASIC_AUTH_HASH_FILE", "CADDY_API_SITE", "CADDY_AUTH_SITE"}
FAULT_TIMEOUT_S = 120.0
RECOVERY_TIMEOUT_S = 300.0   # a restarted service needed 134 s on a shared machine at load 42


def _docker(*args: str) -> str:
    # S603, S607: a docker argv list (no shell) of this suite's own arguments; stderr of inspect holds no value
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=60, check=True).stdout  # noqa: S603, S607


def _inspect(stack, service: str) -> dict:
    (container,) = stack.compose("ps", "-a", "-q", service, timeout=60).stdout.split()
    return json.loads(_docker("inspect", container))[0]


def _values(stack) -> dict[str, str]:
    """{name: value} of the run's secrets, without the empty and short ones ("{}"), which match anything."""
    names = sorted({row.source for row in SECRET_ROWS})
    found = {name: stack.secret_value(name) for name in names if stack.secret_exists(name)}
    return {name: value for name, value in found.items() if len(value) >= 8}


def test_no_container_carries_a_secret_value_in_its_config(e2e_stack):
    with hop("no_secret_env"):
        values = _values(e2e_stack)
        assert len(values) >= 15
        leaks: dict[str, list[str]] = {}
        for service in READERS:
            found = _inspect(e2e_stack, service)
            # substrings, so a password inside a URL counts; Args and Config hold the command, labels and healthcheck
            shown = json.dumps([found["Config"], found["Args"], found["Path"]], ensure_ascii=False)
            leaks[service] = [name for name, value in values.items() if value in shown]
        assert {s: names for s, names in leaks.items() if names} == {}


@pytest.mark.parametrize("service", READERS)
def test_every_secret_is_named_by_its_file(e2e_stack, service):
    with hop("name_file_contract"):
        env = dict(entry.split("=", 1) for entry in _inspect(e2e_stack, service)["Config"]["Env"])
        profile = e2e_stack.config.profile
        rows = [row for row in SECRET_ROWS if service in row.services and profile in row.profiles]
        assert rows, service
        unnamed = [row.name for row in rows if env.get(file_variable(row)) != f"/run/secrets/{row.source}"]
        assert unnamed == []


def test_caddy_holds_only_its_own_variables(e2e_stack):
    with hop("caddy_env"):
        found = _inspect(e2e_stack, "caddy")
        image = json.loads(_docker("image", "inspect", found["Image"]))[0]["Config"]["Env"]
        own = {entry.split("=", 1)[0] for entry in set(found["Config"]["Env"]) - set(image)}
        assert own <= CADDY_VARIABLES, sorted(own - CADDY_VARIABLES)
        assert "BASIC_AUTH_HASH_FILE" in own


async def test_accounts_mail_and_the_clinician_command_work_on_file_secrets(e2e_stack):
    """Register, verify by mail (strict: an SMTP login over STARTTLS) and log in; then the operator's command, which
    ``docker compose exec`` starts without the image's entry script."""
    with hop("account_on_file_secrets"):
        assert (await make_user(e2e_stack)).access_token
    with hop("clinician_on_file_secrets"):   # off call: later suites count the pages of the on-call roster
        clinician = await asyncio.to_thread(provision_clinician, e2e_stack, new_email("clin"), "+15555550123", on_call=False)
        assert clinician.access_token


def test_no_secret_value_appears_in_any_log(e2e_stack):
    with hop("log_secret_scan"):
        for service in MVP_SERVICES:
            assert e2e_stack.call(service, "GET", "/ready").status in (200, 503), service
        values = _values(e2e_stack)
        leaks = {}
        for service in (*READERS, "mailpit"):
            text = e2e_stack.logs(service)   # a local that no assertion shows
            leaks[service] = [name for name, value in values.items() if value in text]
        assert {s: names for s, names in leaks.items() if names} == {}


def _live(stack, service: str) -> bool:
    try:
        return stack.call(service, "GET", "/live", timeout=5.0).status == 200
    except (ComposeError, ConnectionError, ValueError):
        return False


def _exit_codes(container: str, since: float) -> list[int]:
    """The exit code of every stop of ``container`` since then, from Docker's event history: State.ExitCode reads 0
    again as soon as the restart policy has started the next attempt, so a poll of it can miss every exit."""
    out = _docker("events", "--since", str(int(since) + 1), "--until", f"{time.time():.0f}", "--filter", f"container={container}",
                  "--filter", "event=die", "--format", "{{.Actor.Attributes.exitCode}}")
    return [int(code) for code in out.split()]


def _wait_live(stack, service: str) -> None:
    deadline = time.monotonic() + RECOVERY_TIMEOUT_S
    while not _live(stack, service):
        assert time.monotonic() < deadline, f"{service} did not come back"
        time.sleep(2)


@pytest.mark.profile("strict")
# notification-service has no guard of its own for the relay login: without it every crisis page fails at the relay
@pytest.mark.parametrize("service,source", [("user-service", "AUTH_SECRET_KEY"), ("notification-service", "EMAIL_SMTP_PASSWORD")])
def test_an_empty_or_missing_secret_file_stops_the_service(e2e_stack, service, source):
    with hop("missing_secret_fatal"):
        path = e2e_stack.config.run_dir / "secrets" / source
        aside = path.with_name(f".{source}.aside")
        value = path.read_bytes()
        try:
            # (a) an empty file: the strict check in front of the server ends it, again and again (restart: unless-stopped)
            path.write_bytes(b"")   # in place: the running container's mount follows the inode
            e2e_stack.fault.restart(service)
            since, deadline = time.time(), time.monotonic() + FAULT_TIMEOUT_S   # after the stop that restart asked for
            container = _inspect(e2e_stack, service)["Id"]
            while not (codes := _exit_codes(container, since)):
                assert not _live(e2e_stack, service), f"{service} serves without its secret"
                assert time.monotonic() < deadline, f"{service} neither serves nor stops without its secret"
                time.sleep(1)
            assert 0 not in codes
            # (b) no file: the container does not start at all. The error does not name the file here, because compose
            # stops at an earlier step on the broken mount; `compose up` names it (test_mvp_349_dev_secrets.py)
            e2e_stack.fault.stop(service)
            path.rename(aside)
            with pytest.raises(ComposeError):
                e2e_stack.fault.start(service)
            assert _inspect(e2e_stack, service)["State"]["Running"] is False
        finally:
            if aside.exists():
                aside.rename(path)
            path.write_bytes(value)
            e2e_stack.fault.restart(service)
            _wait_live(e2e_stack, service)
