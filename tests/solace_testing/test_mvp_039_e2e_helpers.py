"""Pure helpers of solace_testing.e2e (MVP-039, WS-05.4). No Docker: the live stack is tests/e2e."""
from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode, urlsplit
from uuid import UUID

import httpx
import pyotp
import pytest
import websockets
import yaml

from solace_testing import e2e, e2e_manifest, realinfra

REPO = Path(__file__).resolve().parents[2]
OVERLAY = REPO / "docker-compose.test.yml"

DESCRIBE = """
Consumer group 'solace-group-notification' has no active members.

GROUP                     TOPIC          PARTITION  CURRENT-OFFSET  LOG-END-OFFSET  LAG  CONSUMER-ID  HOST  CLIENT-ID
solace-group-notification solace.safety  0          10              12              2    -            -     -
solace-group-notification solace.safety  1          5               5               0    -            -     -
solace-group-notification solace.users   0          -               7               -    -            -     -
"""


# --------------------------------------------------------------------------------------------- parsers

def test_mvp_039_consumer_group_lag_is_summed_per_topic():
    assert e2e.parse_consumer_groups_describe(DESCRIBE) == {"solace.safety": 2, "solace.users": 7}


def test_mvp_039_consumer_group_without_offsets_counts_the_whole_log_as_lag():
    text = ("GROUP TOPIC PARTITION CURRENT-OFFSET LOG-END-OFFSET LAG CONSUMER-ID HOST CLIENT-ID\n"
            "g t 0 - 3 - c1 /10.0.0.5 c\n")
    assert e2e.parse_consumer_groups_describe(text) == {"t": 3}


def test_mvp_039_missing_consumer_group_raises():
    with pytest.raises(ValueError, match="does not exist"):
        e2e.parse_consumer_groups_describe("\nError: Consumer group 'nope' does not exist.\n")
    with pytest.raises(ValueError, match="no GROUP table"):
        e2e.parse_consumer_groups_describe("something else entirely")


# kafka-consumer-groups prints the table on stdout and the Empty / rebalancing notices on stderr.
TABLE = """
GROUP  TOPIC  PARTITION  CURRENT-OFFSET  LOG-END-OFFSET  LAG  CONSUMER-ID  HOST  CLIENT-ID
g      t1     0          4               6               2    -            -     -
g      t1     1          3               3               0    -            -     -
"""
NOTICES = ("Consumer group 'g' has no active members.", "Warning: Consumer group 'g' is rebalancing.")


def _stack_with_kafka_output(stdout: str, stderr: str) -> tuple[e2e.Stack, list]:
    calls: list = []
    stack = e2e.Stack(urls={}, edge_url="", edge_auth_url="", project="solace-e2e-zzut", mailpit_api="",
                      fake_llm_control="", pg_superuser_dsn=None, config=e2e.StackConfig("dev", "development"),
                      mail=None, llm=None)  # type: ignore[arg-type]

    def compose(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr=stderr)

    stack.compose = compose  # type: ignore[method-assign]
    return stack, calls


@pytest.mark.parametrize("notice", NOTICES)
def test_mvp_039_kafka_lag_reads_the_table_from_stdout_whatever_stderr_says(notice):
    stack, calls = _stack_with_kafka_output(TABLE, notice + "\n")
    assert stack.kafka_lag("g") == {"t1": 2}
    assert calls[0][:3] == ("exec", "-T", "kafka") and calls[0][-2:] == ("--group", "g")


def test_mvp_039_kafka_lag_does_not_take_the_heap_of_the_broker():
    # a second JVM with the broker's 512m does not fit the memory limit of the container
    stack, calls = _stack_with_kafka_output(TABLE, "")
    stack.kafka_lag("g")
    (args,) = calls
    assert args[3:6] == ("env", "KAFKA_HEAP_OPTS=-Xms32m -Xmx96m", "kafka-consumer-groups")


@pytest.mark.parametrize("notice", NOTICES)
def test_mvp_039_a_notice_after_the_table_is_not_a_row(notice):
    assert e2e.parse_consumer_groups_describe(TABLE + notice + "\n") == {"t1": 2}


def test_mvp_039_kafka_lag_reports_a_missing_group_from_either_stream():
    for stdout, stderr in (("", "Error: Consumer group 'g' does not exist.\n"),
                           ("\nError: Consumer group 'g' does not exist.\n", "")):
        stack, _ = _stack_with_kafka_output(stdout, stderr)
        with pytest.raises(ValueError, match="does not exist"):
            stack.kafka_lag("g")


def test_mvp_039_rows_of_another_group_or_without_a_partition_number_are_skipped():
    text = TABLE + "other  t1  0  0  9  9  -  -  -\ng  t2  x  0  9  9  -  -  -\n"
    assert e2e.parse_consumer_groups_describe(text) == {"t1": 2}              # the group of the first row
    assert e2e.parse_consumer_groups_describe(text, group="g") == {"t1": 2}
    assert e2e.parse_consumer_groups_describe(text, group="other") == {"t1": 9}


def test_mvp_039_provision_output_is_the_user_id_and_the_set_password_url():
    uid = UUID("6f1c1f8e-6a7e-4f3b-9d6e-0c1b2a3d4e5f")
    text = f"user_id={uid}\nset_password_url=http://app.e2e.invalid/set-password?token=Tk_123-abc\n"
    assert e2e.parse_provision_output(text) == (uid, "http://app.e2e.invalid/set-password?token=Tk_123-abc")


@pytest.mark.parametrize("text", [
    "user_id=6f1c1f8e-6a7e-4f3b-9d6e-0c1b2a3d4e5f\n",
    "user_id=not-a-uuid\nset_password_url=http://x/set-password?token=SECRET-TOKEN\n",
    "user_id=6f1c1f8e-6a7e-4f3b-9d6e-0c1b2a3d4e5f\nset_password_url=http://x/set-password?token=SECRET-TOKEN\nextra=1\n",
    "set_password_url=http://x/set-password?token=SECRET-TOKEN\nuser_id=6f1c1f8e-6a7e-4f3b-9d6e-0c1b2a3d4e5f\n",
    # a structlog JSON line on stdout that carries the link, and a ':' separator instead of '='
    '{"event":"account_setup_link_issued","link":"http://x/account-setup/SECRET-TOKEN"}\n'
    "user_id=6f1c1f8e-6a7e-4f3b-9d6e-0c1b2a3d4e5f\nset_password_url=http://x/set-password?token=SECRET-TOKEN\n",
    "user_id=6f1c1f8e-6a7e-4f3b-9d6e-0c1b2a3d4e5f\nset_password_url: http://x/account-setup/SECRET-TOKEN\n",
])
def test_mvp_039_provision_output_must_be_exactly_two_lines_and_never_echoes_the_token(text):
    with pytest.raises(ValueError) as info:
        e2e.parse_provision_output(text)
    assert "SECRET-TOKEN" not in str(info.value)


def _hop_text(response: httpx.Response, statuses: tuple[int, ...]) -> str:
    """The text a failing _expect puts into the HopFailure (and so into the CI log)."""
    with pytest.raises(e2e_manifest.HopFailure) as info, e2e_manifest.hop("account_setup"):
        e2e._expect(response, statuses, "account-setup")
    return str(info.value)


def test_mvp_039_an_unexpected_response_never_echoes_its_body():
    # FastAPI's default 422 echoes the request (here the one-time token and the new password) in detail[].input
    body = {"detail": [{"type": "missing", "loc": ["body", "password"], "msg": "Field required",
                        "input": {"token": "ONE-TIME-TOKEN", "new_password": "Aa1-SECRET-PASSWORD"}}]}
    text = _hop_text(httpx.Response(422, json=body), (200, 204))
    assert "HTTP 422" in text and "missing at body.password" in text
    assert "ONE-TIME-TOKEN" not in text and "Aa1-SECRET-PASSWORD" not in text
    tokens = _hop_text(httpx.Response(200, json={"access_token": "JWT-SECRET", "refresh_token": "R-SECRET"}), (201,))
    assert "HTTP 200" in tokens and "JWT-SECRET" not in tokens and "R-SECRET" not in tokens
    plain = _hop_text(httpx.Response(500, text="Traceback ... token=PLAIN-SECRET"), (200,))
    assert "HTTP 500" in plain and "PLAIN-SECRET" not in plain


def test_mvp_039_extract_link_finds_the_url_by_path_prefix():
    text = ("Hello,\nsee https://app.e2e.invalid/help for help.\n"
            "Acknowledge: http://api.e2e.invalid/api/v1/notifications/crisis-alerts/ack/abc123?sig=x1.\n"
            "(or <http://api.e2e.invalid/other>)")
    assert (e2e.extract_link(text, "/api/v1/notifications/crisis-alerts/ack/")
            == "http://api.e2e.invalid/api/v1/notifications/crisis-alerts/ack/abc123?sig=x1")
    assert e2e.extract_link(text, "/other") == "http://api.e2e.invalid/other"
    with pytest.raises(LookupError, match="/verify-email"):
        e2e.extract_link(text, "/verify-email")


def test_mvp_039_new_email_matches_the_mailpit_allow_list():
    for kind in ("user", "clin", "ops", "fallback", "reject"):
        address = e2e.new_email(kind)
        local, domain = address.split("@")
        assert domain == "test.invalid" and local.startswith(f"{kind}-") and len(local) == len(kind) + 13
    assert e2e.new_email("user") != e2e.new_email("user")
    with pytest.raises(ValueError):
        e2e.new_email("admin")


# --------------------------------------------------------------------------------------------- config

_E2E_VARS = ("SOLACE_E2E_PROFILE", "SOLACE_E2E_ENVIRONMENT", "SOLACE_E2E_LANE", "SOLACE_E2E_KEEP", "SOLACE_E2E_REUSE",
             "SOLACE_E2E_RUN_DIR")


@pytest.fixture
def clean_e2e_env(monkeypatch):
    for name in _E2E_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_mvp_039_stack_config_defaults_to_the_dev_profile_of_lane_a(clean_e2e_env, tmp_path):
    import tempfile

    for name in ("TEMP", "TMP", "TMPDIR"):
        clean_e2e_env.setenv(name, str(tmp_path))
    clean_e2e_env.setattr(tempfile, "tempdir", None)
    cfg = e2e.StackConfig.from_env()
    assert (cfg.profile, cfg.environment, cfg.lane, cfg.keep, cfg.reuse) == ("dev", "development", "a", False, False)
    assert cfg.project == "solace-e2e-a"
    assert cfg.run_dir == tmp_path / "solace-e2e" / "solace-e2e-a"
    assert [Path(f).relative_to(REPO).as_posix() for f in cfg.compose_files] == [
        "docker-compose.yml", "docker-compose.test.yml", "docker-compose.observability.yml",
        "infrastructure/test/compose/alertmanager-e2e.yml", "infrastructure/test/compose/loki-e2e.yml",
        "infrastructure/test/compose/llm-dev.yml"]
    assert all(Path(f).is_absolute() for f in cfg.compose_files)


def test_mvp_039_stack_config_strict_defaults_to_production_and_adds_the_prod_file(clean_e2e_env, tmp_path):
    for name, value in {"SOLACE_E2E_PROFILE": "strict", "SOLACE_E2E_LANE": "b2", "SOLACE_E2E_KEEP": "1",
                        "SOLACE_E2E_REUSE": "off", "SOLACE_E2E_RUN_DIR": str(tmp_path / "rd")}.items():
        clean_e2e_env.setenv(name, value)
    cfg = e2e.StackConfig.from_env()
    assert (cfg.profile, cfg.environment, cfg.project, cfg.keep, cfg.reuse) == ("strict", "production", "solace-e2e-b2", True, False)
    assert cfg.run_dir == tmp_path / "rd"
    # the prod file stays second: compose silently ignores `!reset null` in the third or a later file (WS-05.21)
    assert [Path(f).name for f in cfg.compose_files] == [
        "docker-compose.yml", "docker-compose.prod.yml", "docker-compose.test.yml", "docker-compose.observability.yml",
        "alertmanager-e2e.yml", "loki-e2e.yml", "docker-compose.backup.yml"]
    clean_e2e_env.setenv("SOLACE_E2E_ENVIRONMENT", "staging")
    assert e2e.StackConfig.from_env().environment == "staging"


def test_mvp_039_the_alert_files_are_added_together_or_not_at_all(clean_e2e_env, tmp_path):
    # the test fragment alone would be a service without an image, and no stack would render
    clean_e2e_env.setattr(e2e, "OBSERVABILITY_FILE", tmp_path / "docker-compose.observability.yml")
    files = [Path(f).name for f in e2e.StackConfig("dev", "development", run_dir=tmp_path / "rd").compose_files]
    assert files == ["docker-compose.yml", "docker-compose.test.yml", "llm-dev.yml"]


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_mvp_039_a_strict_stack_without_the_backup_file_still_renders(clean_e2e_env, tmp_path, environment):
    """The hop backup_fragment of the drill then says that nothing is backed up, instead of a stack that does not start."""
    clean_e2e_env.setattr(e2e, "BACKUP_FILE", tmp_path / "docker-compose.backup.yml")
    files = [Path(f).name for f in e2e.StackConfig("strict", environment, run_dir=tmp_path / "rd").compose_files]
    assert files[-1] == "loki-e2e.yml" and "docker-compose.backup.yml" not in files


@pytest.mark.parametrize("env", [
    {"SOLACE_E2E_PROFILE": "prod"},
    {"SOLACE_E2E_PROFILE": "strict", "SOLACE_E2E_ENVIRONMENT": "development"},
    {"SOLACE_E2E_PROFILE": "dev", "SOLACE_E2E_ENVIRONMENT": "production"},
    {"SOLACE_E2E_LANE": "Lane A"},
    {"SOLACE_E2E_LANE": ""},
])
def test_mvp_039_stack_config_rejects_bad_settings(clean_e2e_env, env):
    for key, value in env.items():
        clean_e2e_env.setenv(key, value)
    with pytest.raises(ValueError):
        e2e.StackConfig.from_env()


def test_mvp_039_compose_runs_from_a_clean_environment():
    # A shell ENVIRONMENT=test (the pytest process) or a dev secret must never reach compose interpolation.
    environ = {"PATH": "/bin", "SYSTEMROOT": "C:\\Windows", "DOCKER_HOST": "npipe:////./pipe/docker_engine",
               "ENVIRONMENT": "test", "POSTGRES_PASSWORD": "leak", "COMPOSE_FILE": "x.yml", "AUTH_SECRET_KEY": "leak",
               "SOLACE_IMAGE_TAG": "ci-123", "HTTPS_PROXY": "http://proxy:3128"}
    env = e2e._compose_env(environ)
    assert env == {"PATH": "/bin", "SYSTEMROOT": "C:\\Windows", "DOCKER_HOST": "npipe:////./pipe/docker_engine",
                   "SOLACE_IMAGE_TAG": "ci-123", "HTTPS_PROXY": "http://proxy:3128"}


def test_mvp_039_env_file_values_are_unescaped_for_harness_use(tmp_path):
    path = tmp_path / "e2e.env"
    path.write_text('# header without an equals sign\nBASIC_AUTH_HASH="$$2b$$10$$abc"\nPLAIN=v=1\nEMPTY=""\n',
                    encoding="utf-8")
    assert e2e.read_env_file(path) == {"BASIC_AUTH_HASH": "$2b$10$abc", "PLAIN": "v=1", "EMPTY": ""}


# --------------------------------------------------------------------------------------------- scrubbing

_REDIS_PASSWORD = "redis-pw-" + "a" * 24
_SECRET_VALUES = {
    "REDIS_PASSWORD": _REDIS_PASSWORD,
    "REDIS_URL": f"redis://:{_REDIS_PASSWORD}@redis:6379/0",   # holds another secret: the longer one goes first
    "AUTH_SECRET_KEY": "auth-" + "b" * 40,
    "BASIC_AUTH_HASH": "$2b$10$" + "c" * 53,
}


def _write_run_env(run_dir: Path) -> None:
    lines = ['ENVIRONMENT="production"', 'E2E_SMTP_TLS_MODE="starttls"']
    lines += [f'{k}="{v.replace("$", "$$")}"' for k, v in _SECRET_VALUES.items()]
    (run_dir / "e2e.env").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("stream", ["stderr", "stdout"])  # stdout is the message when stderr is empty
def test_mvp_039_compose_errors_are_scrubbed_of_every_generated_secret(tmp_path, monkeypatch, stream):
    _write_run_env(tmp_path)
    leak = " ".join(_SECRET_VALUES.values())
    script = f"import sys; sys.{stream}.write({leak!r} + ' production'); sys.exit(1)"
    monkeypatch.setattr(e2e, "_compose_argv", lambda project, env_file, files: [sys.executable, "-c", script])
    config = e2e.StackConfig("strict", "production", lane="zzut", run_dir=tmp_path)
    for failing in (lambda: e2e._compose(config, ["up", "-d"]),
                    lambda: e2e.compose_config(config.compose_files, config.env_file)):
        with pytest.raises(e2e.ComposeError) as info:
            failing()
        text = str(info.value)
        assert text.count("***") == len(_SECRET_VALUES) and "production" in text        # public values stay
        assert not any(value in text for value in _SECRET_VALUES.values())
        assert _REDIS_PASSWORD[:12] not in text                                           # no partial leftovers


def _write_run_files(run_dir: Path) -> None:
    """A strict run: the values are files, and e2e.env only names them."""
    (run_dir / "secrets").mkdir()
    for name, value in {**_SECRET_VALUES, "ENCRYPTION_RETIRED_KEYS_JSON": "{}", "SMS_AUTH_TOKEN": ""}.items():
        (run_dir / "secrets" / name).write_text(value, encoding="utf-8")
    (run_dir / "secrets" / "e2e-ca.crt").write_text("public material", encoding="utf-8")
    (run_dir / "e2e.env").write_text('ENVIRONMENT="production"\nE2E_BASIC_AUTH_PASSWORD="basic-pw-0123456789"\n'
                                     'AUTH_SECRET_KEY_FILE="/run/secrets/AUTH_SECRET_KEY"\n', encoding="utf-8")


@pytest.mark.parametrize("stream", ["stderr", "stdout"])
def test_mvp_039_compose_errors_are_scrubbed_of_the_secret_files(tmp_path, monkeypatch, stream):
    _write_run_files(tmp_path)
    leak = " ".join([*_SECRET_VALUES.values(), "basic-pw-0123456789"])
    script = f"import sys; sys.{stream}.write({leak!r} + ' {{}} /run/secrets/AUTH_SECRET_KEY public material'); sys.exit(1)"
    monkeypatch.setattr(e2e, "_compose_argv", lambda project, env_file, files: [sys.executable, "-c", script])
    config = e2e.StackConfig("strict", "production", lane="zzut", run_dir=tmp_path)
    for failing in (lambda: e2e._compose(config, ["up", "-d"]),
                    lambda: e2e.compose_config(config.compose_files, config.env_file)):
        with pytest.raises(e2e.ComposeError) as info:
            failing()
        text = str(info.value)
        assert not any(value in text for value in (*_SECRET_VALUES.values(), "basic-pw-0123456789"))
        assert text.count("***") == len(_SECRET_VALUES) + 1
        # what helps to read the error stays: a path, a certificate, an empty JSON list
        assert "{} /run/secrets/AUTH_SECRET_KEY public material" in text


def test_mvp_039_secret_value_reads_the_run_whatever_form_it_has(tmp_path):
    def stack(run_dir):
        return SimpleNamespace(config=SimpleNamespace(env_file=run_dir / "e2e.env", run_dir=run_dir))

    dev, strict = tmp_path / "dev", tmp_path / "strict"
    for run_dir, write in ((dev, _write_run_env), (strict, _write_run_files)):
        run_dir.mkdir()
        write(run_dir)
        for name, value in _SECRET_VALUES.items():
            assert e2e.Stack.secret_exists(stack(run_dir), name)
            assert e2e.Stack.secret_value(stack(run_dir), name) == value
        assert not e2e.Stack.secret_exists(stack(run_dir), "BACKUP_ENCRYPTION_KEY")
        with pytest.raises(KeyError, match="BACKUP_ENCRYPTION_KEY"):
            e2e.Stack.secret_value(stack(run_dir), "BACKUP_ENCRYPTION_KEY")
    for name in ("../e2e.env", "e2e-ca.crt", "/etc/hostname"):   # a secret name, never a path
        assert not e2e.Stack.secret_exists(stack(strict), name)


@pytest.mark.parametrize("name", ["AUTH_PRIVATE_KEY_PEM", "SERVICE_TOKEN_PRIVATE_KEY_PEM.user-service"])
def test_mvp_209_a_signing_key_is_a_secret_of_the_run_in_whole_and_in_part(tmp_path, name):
    _write_run_files(tmp_path)
    body = ["MIIsyntheticAAAA" * 4, "syntheticBBBBBBB" * 4, "syntheticCCC=="]
    pem = "\n".join(["-----BEGIN PRIVATE KEY-----", *body, "-----END PRIVATE KEY-----"])
    (tmp_path / "secrets" / name).write_text(pem, encoding="utf-8")
    stack = SimpleNamespace(config=SimpleNamespace(env_file=tmp_path / "e2e.env", run_dir=tmp_path))
    assert e2e.Stack.secret_exists(stack, name) and e2e.Stack.secret_value(stack, name) == pem
    hidden = e2e._hidden_values(tmp_path / "e2e.env")
    # a message shows a key as it is, as one JSON string, or in single lines (a log driver splits it)
    for text in (pem, json.dumps({"key": pem}), f"api | {body[1]}\napi | {body[2]}"):
        shown = e2e._scrub(text, hidden)
        assert not [line for line in body if line in shown], text[:20]


def test_mvp_039_no_registry_secret_is_treated_as_public():
    data = yaml.safe_load((REPO / "deploy" / "env" / "env-contract.yaml").read_text(encoding="utf-8"))
    secret_sources = {row.get("source") or row["name"] for row in data["variables"] if row.get("secret")}
    secret_sources |= {"E2E_BASIC_AUTH_PASSWORD", "REDIS_URL"}                               # generator extras
    assert secret_sources and not secret_sources & e2e._PUBLIC_ENV_KEYS


# --------------------------------------------------------------------------------------------- the run dir

@pytest.mark.parametrize("make", [
    lambda: e2e.ROOT, lambda: e2e.ROOT / "tests", lambda: e2e.ROOT.parent, lambda: Path.home(),
    lambda: Path(e2e.ROOT.anchor), lambda: Path(Path.home().anchor),
])
def test_mvp_039_run_dir_is_never_the_repo_home_or_a_drive_root(make):
    with pytest.raises(ValueError, match="run dir"):
        e2e.StackConfig("dev", "development", run_dir=make())


def _marked(path: Path) -> Path:
    path.mkdir()
    (path / e2e.RUN_MARKER).write_text("solace-e2e run dir\n", encoding="utf-8")
    (path / "e2e.env").write_text("", encoding="utf-8")
    return path


def test_mvp_039_only_a_marked_or_empty_run_dir_is_ever_deleted(tmp_path, monkeypatch):
    from scripts.test import gen_e2e_env

    assert e2e.RUN_MARKER == gen_e2e_env.RUN_MARKER and e2e.BACKUP_TARGET_NAME == gen_e2e_env.BACKUP_TARGET
    monkeypatch.setattr(e2e, "_remove_project", lambda config: None)
    monkeypatch.setattr(e2e, "_generate_env", lambda config: (_ for _ in ()).throw(RuntimeError("generator reached")))
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("operator data", encoding="utf-8")
    config = e2e.StackConfig("dev", "development", lane="zzut", run_dir=foreign)
    with pytest.raises(RuntimeError, match="not an e2e run dir"):
        e2e._teardown(config, strict=True)                                 # stop_stack and 'down'
    with pytest.raises(RuntimeError, match="not an e2e run dir"):
        e2e._start(config)                                                 # a fresh start clears the run dir first
    assert (foreign / "keep.txt").is_file()

    for directory in (_marked(tmp_path / "marked"), tmp_path / "empty"):
        directory.mkdir(exist_ok=True)
        e2e._teardown(replace(config, run_dir=directory), strict=True)
        assert not directory.exists()
    with pytest.raises(RuntimeError, match="generator reached"):          # marked: cleared, then generated anew
        e2e._start(replace(config, run_dir=_marked(tmp_path / "again")))
    assert not (tmp_path / "again").exists()


def _root_owned_target(run_dir: Path, monkeypatch, *, helps: bool = True) -> list[list[str]]:
    """A run whose backups the user cannot delete, because the container wrote them as root. Returns the commands run."""
    target, ran = run_dir / "backup-target", []
    (target / "base").mkdir(parents=True)
    (target / "base" / "base.tar.gz.gpg").write_bytes(b"x")
    rmtree = shutil.rmtree

    def refuse(path, *args, **kwargs):
        if (target / "base").exists() and Path(path) in (target, run_dir):
            raise PermissionError(13, "Permission denied")
        rmtree(path, *args, **kwargs)

    def run(argv, args, **kwargs):
        ran.append(argv)
        if helps:
            rmtree(target / "base")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(e2e.shutil, "rmtree", refuse)
    monkeypatch.setattr(e2e, "_run", run)
    return ran


@pytest.mark.parametrize(("tag", "image"), [(None, "dev"), ("", "dev"), ("ci-1", "ci-1")])
def test_mvp_039_backups_of_root_do_not_stop_the_cleanup(tmp_path, monkeypatch, tag, image):
    monkeypatch.delenv("SOLACE_IMAGE_TAG", raising=False)
    if tag is not None:
        monkeypatch.setenv("SOLACE_IMAGE_TAG", tag)
    run_dir = _marked(tmp_path / "run")
    ran = _root_owned_target(run_dir, monkeypatch)
    e2e._remove_run_dir(run_dir)
    assert not run_dir.exists()
    [argv] = ran
    # it sees the target alone, and no network
    assert [argv[i + 1] for i, a in enumerate(argv) if a in ("-v", "--volume")] == [f"{run_dir / 'backup-target'}:/backup-target"]
    assert argv[:3] == ["docker", "run", "--rm"] and argv[argv.index("--network") + 1] == "none"
    assert f"solace/pg-backup:{image}" in argv and "/backup-target" in argv


def test_mvp_039_a_run_dir_that_cannot_be_emptied_keeps_its_marker(tmp_path, monkeypatch):
    """Without the marker the next run would refuse to delete it."""
    run_dir = _marked(tmp_path / "run")
    _root_owned_target(run_dir, monkeypatch, helps=False)
    with pytest.raises(PermissionError):
        e2e._remove_run_dir(run_dir)
    assert (run_dir / e2e.RUN_MARKER).is_file()


# --------------------------------------------------------------------------------------------- one-off containers

@pytest.fixture
def docker_cli(monkeypatch, tmp_path):
    """``docker_cli(answer)``: every docker command goes to ``answer(words)``, whose result is an exit code, an output or an
    error to raise. Returns the config of a run and the list of the commands."""
    def _install(answer):
        ran = []

        def run(argv, **kwargs):
            words = argv[1:]
            if words[0] == "compose":       # without the options of the project
                words = ["compose", *words[words.index("up" if "up" in words else "down" if "down" in words else "run"):]]
            ran.append(words)
            result = answer(words)
            if isinstance(result, BaseException):
                raise result
            code, out = result if isinstance(result, tuple) else (result, "")
            return subprocess.CompletedProcess(argv, code, out, "Resource is still in use" if code == 0 else "it failed")

        monkeypatch.setattr(e2e.subprocess, "run", run)
        monkeypatch.setattr(e2e.time, "sleep", lambda seconds: None)
        return e2e.StackConfig("dev", "development", lane="zzut", run_dir=tmp_path / "run"), ran

    return _install


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("docker", 5), KeyboardInterrupt(), pytest.fail.Exception("Timeout")],
                         ids=["the timeout of the command", "an interrupt", "the timeout of the test"])
@pytest.mark.parametrize("cleanup", [0, 1, subprocess.TimeoutExpired("docker", 5)], ids=["removed", "refused", "no answer"])
def test_mvp_039_a_run_that_is_cut_off_takes_its_container_with_it(docker_cli, error, cleanup):
    config, ran = docker_cli(lambda words: error if words[0] == "compose" else cleanup)
    expected = e2e.ComposeError if isinstance(error, subprocess.TimeoutExpired) else type(error)
    with pytest.raises(expected) as seen:           # the first error, also when the removal fails
        e2e._compose(config, ["run", "--rm", "-T", "backup", "backup-now"], timeout=5)
    if expected is e2e.ComposeError:
        assert str(seen.value) == "docker compose run --rm -T did not finish within 5s"
    [command, removal] = ran
    name = command[command.index("--name") + 1]
    assert command == ["compose", "run", "--name", name, "--rm", "-T", "backup", "backup-now"]
    assert name.startswith("solace-e2e-zzut-") and removal == ["rm", "-f", "-v", name]


def test_mvp_039_only_a_run_that_did_not_end_well_is_cleaned_up(docker_cli):
    config, ran = docker_cli(lambda words: 0)
    e2e._compose(config, ["run", "--rm", "-T", "backup", "status"])
    e2e._compose(config, ["run", "--rm", "-T", "backup", "status"])
    e2e._compose(config, ["up", "-d"])
    assert [words[1] for words in ran] == ["run", "run", "up"] and "--name" not in ran[2]
    assert ran[0][3] != ran[1][3]                   # two at a time do not get in each other's way
    config, ran = docker_cli(lambda words: 1 if words[0] == "compose" else 0)
    assert e2e._compose(config, ["run", "--rm", "-T", "backup", "status"], check=False).returncode == 1
    assert ran[1][:3] == ["rm", "-f", "-v"]         # a client that lost the daemon also ends with an error


def test_mvp_039_the_container_that_deletes_the_backups_goes_too(docker_cli, tmp_path, monkeypatch):
    run_dir = _marked(tmp_path / "root")
    _root_owned_target(run_dir, monkeypatch)
    monkeypatch.undo()
    monkeypatch.setattr(e2e.shutil, "rmtree", lambda path: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
    _, ran = docker_cli(lambda words: subprocess.TimeoutExpired("docker", 5) if words[0] == "run" else 0)
    with pytest.raises(e2e.ComposeError, match="^docker run --rm .*did not finish"):
        e2e._remove_run_dir(run_dir)
    [command, removal] = ran
    assert removal == ["rm", "-f", "-v", command[command.index("--name") + 1]] and (run_dir / e2e.RUN_MARKER).is_file()


class _Project:
    """What Docker holds of a project. ``down`` ignores the one-off containers and all that they use, and exits 0."""

    def __init__(self, *, one_off: bool = True, held: tuple[str, ...] = (), late: bool = False):
        self.containers, self.one_offs, self.held, self.late = ["p-db-1"], ["p-run-1"] if one_off else [], held, late
        self.volumes, self.networks = ["p_data"], ["p_default"]

    def __call__(self, words):
        if words[0] == "compose":
            self.containers = []
            if not self.one_offs:
                self.volumes = [name for name in self.volumes if name in self.held]
                self.networks = [name for name in self.networks if name in self.held]
            if self.late:                                           # its client was killed while it made the container
                self.one_offs, self.volumes, self.late = ["p-run-2"], ["p_data"], False
            return 0
        if words[0] == "rm":
            self.one_offs = [name for name in self.one_offs if name not in words or name in self.held]
            return 0
        assert "label=com.docker.compose.project=solace-e2e-zzut" in words
        if words[0] == "ps":
            assert "-a" in words
            found = self.one_offs if "label=com.docker.compose.oneoff=True" in words else self.containers + self.one_offs
        else:
            found = {"volume": self.volumes, "network": self.networks}[words[0]]
        return 0, "".join(f"{name}\n" for name in found)


@pytest.mark.parametrize("state", [{}, {"one_off": False}, {"late": True}], ids=["a one-off", "none", "a late one"])
def test_mvp_039_the_cleanup_of_a_project_is_whole(docker_cli, state):
    project = _Project(**state)
    config, _ = docker_cli(project)
    e2e._remove_project(config)
    assert (project.containers, project.one_offs, project.volumes, project.networks) == ([], [], [], [])


@pytest.mark.parametrize(("held", "named"), [
    (("p_data",), "behind: volume p_data"), (("p_default",), "behind: network p_default"),
    (("p-run-1",), "behind: container p-run-1, volume p_data, network p_default")])
def test_mvp_039_a_cleanup_that_is_not_whole_fails_and_keeps_the_run_dir(docker_cli, held, named):
    config, _ = docker_cli(_Project(held=held))
    _marked(config.run_dir)
    with pytest.raises(e2e.ComposeError, match=f"{named}$"):
        e2e._teardown(config, strict=True)
    with pytest.raises(e2e.ComposeError, match=f"{named}$"):        # and nothing new starts on what is left
        e2e._start(config)
    assert (config.run_dir / e2e.RUN_MARKER).is_file()


# --------------------------------------------------------------------------------------------- new ports after a restart

def test_mvp_039_reattach_reads_the_ports_that_docker_chose_after_a_restart(monkeypatch):
    ports = {("caddy", 8080): 1001, ("caddy", 8081): 1002, ("mailpit", 8025): 1003, ("fake-llm", 8080): 1004,
             ("loki", 3100): 1005}
    monkeypatch.setattr(e2e, "_published", lambda config, service, port: f"http://127.0.0.1:{ports[service, port]}")
    monkeypatch.setattr(e2e, "_wait_http", lambda url, what: None)
    config = SimpleNamespace(project="solace-e2e-zzut", compose_files=[str(e2e.LOKI_FILE)])
    stack = shared = e2e.attach_stack(config)
    assert stack.urls["loki"] == "http://127.0.0.1:1005" and stack.urls["safety-service"] == "http://safety-service:8002"
    assert (stack.edge_url, stack.edge_auth_url) == ("http://127.0.0.1:1001", "http://127.0.0.1:1002")
    stack.not_live = frozenset({"therapy-service"})
    ports.update({key: port + 1000 for key, port in ports.items()})
    stack.reattach()
    assert shared.edge_url == "http://127.0.0.1:2001" and shared.edge_auth_url == "http://127.0.0.1:2002"
    assert shared.mailpit_api == "http://127.0.0.1:2003" and shared.fake_llm_control == "http://127.0.0.1:2004/__control"
    assert shared.urls["loki"] == "http://127.0.0.1:2005"
    fresh = e2e.attach_stack(config)
    assert vars(shared.mail) == vars(fresh.mail) and vars(shared.llm) == vars(fresh.llm)
    assert shared.config is config and shared.not_live == {"therapy-service"} and shared.fault._stack is shared


# --------------------------------------------------------------------------------------------- the e2e conftest

class _FakeItem:
    def __init__(self, path: Path, obj=None) -> None:
        self.path, self.obj, self._marks = path, obj, []

    def add_marker(self, marker, append: bool = True) -> None:
        mark = getattr(marker, "mark", marker)
        self._marks.append(mark) if append else self._marks.insert(0, mark)

    def iter_markers(self, name=None):
        return (m for m in self._marks if name is None or m.name == name)

    def get_closest_marker(self, name, default=None):
        return next(self.iter_markers(name), default)


def test_mvp_039_the_default_e2e_timeout_bounds_the_test_function_only():
    # The session fixture builds the stack inside the first test's setup, bounded by start_stack's own timeouts
    # (UP_TIMEOUT_S for a cold build); the default 900 s per-test timeout must not cover that setup.
    spec = importlib.util.spec_from_file_location("_e2e_conftest_under_test", REPO / "tests" / "e2e" / "conftest.py")
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)
    item = _FakeItem(REPO / "tests" / "e2e" / "test_probe.py")
    config = SimpleNamespace(pluginmanager=SimpleNamespace(hasplugin=lambda name: name == "timeout"))
    conftest.pytest_collection_modifyitems(config, [item])
    mark = item.get_closest_marker("timeout")
    assert mark.args == (900,) and mark.kwargs == {"func_only": True}
    assert item.get_closest_marker("e2e") and item.get_closest_marker("integration")


# --------------------------------------------------------------------------------------------- the overlay

def _overlay() -> dict:
    return e2e.load_compose_yaml(OVERLAY.read_text(encoding="utf-8"))


def test_mvp_039_overlay_allowed_keys_are_exactly_what_the_overlay_sets():
    services = _overlay()["services"]
    app_env = {key for name in e2e.MVP_SERVICES for key in services[name]["environment"]}
    app_service_keys = ({key for name in e2e.MVP_SERVICES for key in services[name]}
                        - set(e2e.OVERLAY_RESET_KEYS) - {"environment"})
    caddy_env = set(services["caddy"]["environment"])
    assert app_service_keys == {"secrets"}                     # the e2e CA mount, the one non-env key
    assert app_env | caddy_env | app_service_keys == set(e2e.OVERLAY_ALLOWED_KEYS)
    # every app service gets the shared set; user-service also lets @test.invalid register (WS-14.1 setting) and
    # builds its account links on the harness's app host (WS-14.6)
    assert e2e.OVERLAY_USER_ENV_KEYS == {
        "USER_EMAIL_ALLOW_SPECIAL_USE_TLDS", "USER_SERVICE_FRONTEND_URL",
        # Google sign-in against the stub provider (WS-05.12)
        "GOOGLE_OAUTH_ISSUER", "GOOGLE_OAUTH_AUTHORIZE_URL", "GOOGLE_OAUTH_TOKEN_URL", "GOOGLE_OAUTH_JWKS_URL",
        "GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_REDIRECT_URI", "OAUTH_ALLOWED_REDIRECT_ORIGINS"}
    for name in e2e.MVP_SERVICES:
        extra = e2e.OVERLAY_USER_ENV_KEYS if name == "user-service" else set()
        assert set(services[name]["environment"]) == set(e2e.OVERLAY_APP_ENV_KEYS) | extra, name
    assert services["user-service"]["environment"]["USER_EMAIL_ALLOW_SPECIAL_USE_TLDS"] == "invalid"
    # D-04 (WS-05.21): Bedrock with the LLM off, and none of the dev-only names (infrastructure/test/compose/llm-dev.yml)
    assert {k: v for k, v in services["user-service"]["environment"].items() if k.startswith(("LLM_", "BEDROCK_"))} == {
        "LLM_PROVIDER": "bedrock", "LLM_PHI_EGRESS_APPROVED": "false", "LLM_ENABLE_CACHING": "false"}
    assert services["user-service"]["environment"]["USER_SERVICE_FRONTEND_URL"] == "http://app.e2e.invalid"
    assert e2e.OVERLAY_CADDY_ENV_KEYS == caddy_env == {"CADDY_API_SITE", "CADDY_AUTH_SITE", "DOMAIN"}
    assert services["notification-service"]["environment"]["EMAIL_SMTP_HOST"] == "mailpit"


def test_mvp_039_overlay_never_touches_build_image_or_other_keys_of_a_base_service():
    services = _overlay()["services"]
    for name, spec in services.items():
        if name in e2e.OVERLAY_SERVICES:
            continue
        allowed = set(e2e.OVERLAY_RESET_KEYS)
        if name in e2e.MVP_SERVICES:
            allowed |= {"environment", "secrets"}
        elif name == "caddy":
            allowed |= {"environment"}
        assert set(e2e.OVERLAY_RESET_KEYS) <= set(spec) <= allowed, (name, set(spec) ^ allowed)
        assert spec["container_name"] is None and spec["env_file"] == []
        assert spec["ports"] == (["127.0.0.1::8080", "127.0.0.1::8081"] if name == "caddy" else []), name
    assert set(e2e.OVERLAY_SERVICES) == {"fake-llm", "mailpit", "stub-oidc"}


def test_mvp_039_overlay_mounts_the_e2e_ca_on_every_app_service_from_the_run_secrets_dir():
    doc = _overlay()
    for name in e2e.MVP_SERVICES:
        assert doc["services"][name]["secrets"] == [e2e.OVERLAY_APP_SECRET], name   # /run/secrets/e2e-ca.crt
    assert e2e.OVERLAY_APP_SECRET == "e2e-ca.crt"
    source = doc["secrets"][e2e.OVERLAY_APP_SECRET]["file"]
    assert source.startswith("${SOLACE_SECRETS_DIR:?") and source.endswith("}/e2e-ca.crt")
    # the env file points the services at exactly that mount in strict
    assert doc["services"]["user-service"]["environment"]["SSL_CERT_FILE"] == "${E2E_SSL_CERT_FILE:-}"


def test_mvp_039_overlay_test_doubles_publish_only_loopback_ephemeral_ports():
    services = _overlay()["services"]
    assert services["fake-llm"]["ports"] == ["127.0.0.1::8080"] and services["fake-llm"]["networks"] == ["backend"]
    mailpit = services["mailpit"]
    assert mailpit["ports"] == ["127.0.0.1::8025"] and set(mailpit["networks"]) == {"backend", "monitoring"}
    assert mailpit["image"].startswith("axllent/mailpit@sha256:") and len(mailpit["image"].split(":")[-1]) == 64
    # compose needs "$$" for the regex anchor; the container sees a single "$"
    assert mailpit["environment"]["MP_SMTP_ALLOWED_RECIPIENTS"] == r"^(user|clin|fallback|ops)-[A-Za-z0-9.-]*@test\.invalid$$"


COMPOSE_SNIPPET = """\
services:
  postgres:
    image: postgres:16-alpine
    container_name: !reset null
    ports: !reset []
    env_file: !reset
  redis:
    image: !override redis:7-alpine
    command: !override ["redis-server", "--appendonly", "yes"]
  kafka:
    image: confluentinc/cp-kafka:7.5.0
    environment: !override {KAFKA_BROKER_ID: 1}
  mailhog:
    image: !reset
"""


def test_mvp_039_compose_yaml_loader_keeps_reset_and_override_values():
    doc = realinfra.load_compose_yaml(COMPOSE_SNIPPET)
    postgres, redis, kafka = (doc["services"][n] for n in ("postgres", "redis", "kafka"))
    assert postgres == {"image": "postgres:16-alpine", "container_name": None, "ports": [], "env_file": None}
    assert redis == {"image": "redis:7-alpine", "command": ["redis-server", "--appendonly", "yes"]}
    assert kafka["environment"] == {"KAFKA_BROKER_ID": 1} and doc["services"]["mailhog"] == {"image": None}
    assert e2e.load_compose_yaml is realinfra.load_compose_yaml           # one implementation
    # a subclass: plain yaml.safe_load is not patched and still refuses the compose tags
    assert "!reset" not in yaml.SafeLoader.yaml_constructors and "!override" not in yaml.SafeLoader.yaml_constructors
    with pytest.raises(yaml.constructor.ConstructorError):
        yaml.safe_load("a: !reset null")


def test_mvp_039_image_refs_read_compose_tags(tmp_path):
    compose = tmp_path / "docker-compose.test.yml"
    compose.write_text(COMPOSE_SNIPPET, encoding="utf-8")
    refs = realinfra._image_refs([compose])
    assert refs["postgres"] == "postgres:16-alpine" and refs["redis"] == "redis:7-alpine"
    assert refs["kafka"] == "confluentinc/cp-kafka:7.5.0" and "mailhog" not in refs   # !reset image: no image
    assert refs["mailpit"] == realinfra.MAILPIT_FALLBACK_IMAGE


def test_mvp_039_realinfra_imports_on_its_own_and_pins_mailpit_from_the_overlay():
    # A fresh interpreter that imports realinfra first (no solace_testing.e2e): IMAGE_REFS is read from the overlay
    # too (its tags parse), and plain yaml.safe_load still refuses the tags afterwards. The overlay's digest equals
    # MAILPIT_FALLBACK_IMAGE today, so the value alone cannot show the overlay was read: COMPOSE_FILES must name it.
    code = ("import solace_testing.realinfra as r, sys, yaml; "
            "print(r.IMAGE_REFS['mailpit']); "
            "print('solace_testing.e2e' in sys.modules); "
            "print(r.COMPOSE_FILES[-1].as_posix()); "
            "yaml.safe_load('a: !reset null')")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=120)  # noqa: S603
    lines = proc.stdout.strip().splitlines()
    assert lines[:3] == [_overlay()["services"]["mailpit"]["image"], "False", OVERLAY.as_posix()], proc.stderr[-2000:]
    assert proc.returncode != 0 and "ConstructorError" in proc.stderr


def test_mvp_039_image_refs_take_mailpit_from_the_overlay_file(tmp_path):
    # the real overlay text with a digest that differs from the fallback: _image_refs must return that one
    digest = "sha256:" + "1" * 64
    text = OVERLAY.read_text(encoding="utf-8")
    pinned = _overlay()["services"]["mailpit"]["image"]
    assert pinned in text and digest not in pinned
    overlay = tmp_path / "docker-compose.test.yml"
    overlay.write_text(text.replace(pinned, f"axllent/mailpit@{digest}"), encoding="utf-8")
    refs = realinfra._image_refs([e2e.BASE_FILE, overlay])
    assert refs["mailpit"] == f"axllent/mailpit@{digest}" != realinfra.MAILPIT_FALLBACK_IMAGE


def test_mvp_039_tests_realinfra_collects_in_its_own_process():
    # The CI realinfra tier runs tests/realinfra as its own pytest process; its conftest imports realinfra while
    # docker-compose.test.yml (with !reset tags) is present. --collect-only: no fixture runs, no container starts.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SOLACE_", "PYTEST_"))}
    env.update({"PYTHONPATH": os.pathsep.join((str(REPO), str(REPO / "src"))), "ENVIRONMENT": "test"})
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests/realinfra/realinfra-harness-e2e", "--collect-only",  # noqa: S603
                           "-q", "-o", "addopts=", "-p", "no:logging", "-p", "no:cacheprovider"],
                          capture_output=True, text=True, cwd=REPO, env=env, timeout=300)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "ConstructorError" not in output, output[-3000:]
    assert " collected" in output


# --------------------------------------------------------------------------------------------- manifest-driven tolerance

_MANIFEST = """version: 1
entries:
  - test_id: "tests/e2e/test_mvp_039_stack_selftest.py::test_mvp_039_call_reaches_each_service[notification-service]"
    expected_failing_hop: service_live
    target_wave: 0
    reason: cannot boot before its W0 phase-B adoption (MVP-006)
  - test_id: "tests/e2e/test_mvp_039_stack_selftest.py::test_mvp_039_call_reaches_each_service[memory-service]"
    expected_failing_hop: service_live
    target_wave: 1
    reason: r
    profiles: [strict]
  - test_id: "tests/e2e/test_mvp_039_stack_selftest.py::test_mvp_039_call_reaches_each_service[therapy-service]"
    expected_failing_hop: register
    target_wave: 1
    reason: another hop does not excuse a dead service
shortcuts: []
"""


def test_mvp_039_only_services_the_manifest_expects_down_may_be_down(tmp_path):
    (tmp_path / "expected_failures.yaml").write_text(_MANIFEST, encoding="utf-8")
    down = e2e.services_allowed_down
    assert down("dev", manifest_dir=tmp_path, environ={}) == frozenset({"notification-service"})
    assert down("strict", manifest_dir=tmp_path, environ={}) == frozenset({"notification-service", "memory-service"})
    # due at the barrier of its target wave: the stack must bring the service up
    assert down("strict", manifest_dir=tmp_path, environ={"SOLACE_BARRIER_WAVE": "0"}) == frozenset({"memory-service"})
    assert down("strict", manifest_dir=tmp_path, environ={"SOLACE_BARRIER_WAVE": "1"}) == frozenset()
    assert down("dev", manifest_dir=tmp_path / "none", environ={}) == frozenset()


# --------------------------------------------------------------------------------------------- in-container scripts

class _Echo(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        status = 418 if self.path.startswith("/teapot") else 200
        out = json.dumps({"method": self.command, "path": self.path, "body": body.decode(),
                          "x": self.headers.get("X-Test"), "ct": self.headers.get("Content-Type")}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler's name
        self._reply()

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler's name
        self._reply()


@pytest.fixture
def echo_port():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _run_call(argv):
    assert argv[0] == "python"
    return subprocess.run([sys.executable, *argv[1:]], capture_output=True, text=True, timeout=60)  # noqa: S603


def test_mvp_039_call_script_makes_one_request_and_reports_status_and_body(echo_port):
    argv = e2e._call_argv(echo_port, "POST", "/api/v1/x?q=1", json={"message": "hi \"there\" 'x' $HOME"},
                          headers={"X-Test": "yes"}, timeout=5)
    assert all(arg.isascii() and "\n" not in arg and '"' not in arg for arg in argv[2:]), argv
    proc = _run_call(argv)
    result = e2e._parse_call_output(proc.stdout)
    assert result.status == 200
    assert result.json["method"] == "POST" and result.json["path"] == "/api/v1/x?q=1" and result.json["x"] == "yes"
    assert json.loads(result.json["body"]) == {"message": "hi \"there\" 'x' $HOME"} and result.json["ct"] == "application/json"
    teapot = e2e._parse_call_output(_run_call(e2e._call_argv(echo_port, "GET", "/teapot", timeout=5)).stdout)
    assert teapot.status == 418 and teapot.json["method"] == "GET"


async def test_mvp_039_edge_posts_a_form_as_a_browser_does(echo_port):
    stack, _ = _stack_with_kafka_output("", "")
    stack.edge_url = f"http://127.0.0.1:{echo_port}"
    seen = (await stack.edge("POST", "/ack/t", data={"level": "HIGH", "note": "a b&c"})).json()
    assert seen["ct"] == "application/x-www-form-urlencoded" and seen["body"] == "level=HIGH&note=a+b%26c"
    seen = (await stack.edge("POST", "/chat", json={"message": "hi"})).json()
    assert seen["ct"] == "application/json" and json.loads(seen["body"]) == {"message": "hi"}
    seen = (await stack.edge("POST", "/ack/t")).json()
    assert (seen["ct"], seen["body"]) == (None, "")


def test_mvp_039_call_script_reports_a_refused_connection(echo_port):
    proc = _run_call(e2e._call_argv(1, "GET", "/live", timeout=2))
    with pytest.raises(ConnectionError):
        e2e._parse_call_output(proc.stdout)


def test_mvp_039_sql_wraps_the_query_and_binds_parameters_as_psql_variables():
    argv, stdin = e2e._psql_invocation("SELECT id FROM users WHERE email = :'p1' AND role = :'p2';", ("a@test.invalid", "x'y"))
    assert argv[:2] == ["psql", "-X"] and "ON_ERROR_STOP=1" in argv and "postgres" in argv and "solace" in argv
    assert argv[argv.index("p1=a@test.invalid") - 1] == "-v" and "p2=x'y" in argv
    assert stdin.strip() == ("WITH t AS (SELECT id FROM users WHERE email = :'p1' AND role = :'p2') "
                             "SELECT coalesce(json_agg(t), '[]'::json) FROM t;")


def test_mvp_349_the_clinician_command_runs_through_the_entry_script(monkeypatch, tmp_path):
    """``docker compose exec`` skips the image's entry script, so a secret that arrives as a file would be missing."""
    seen = []

    def _exec(config, args, **kwargs):
        seen.append(list(args))
        return subprocess.CompletedProcess(args, 1, "", "stopped by the test")

    monkeypatch.setattr(e2e, "_compose", _exec)
    stack = SimpleNamespace(config=SimpleNamespace(env_file=tmp_path / "absent.env"))
    with pytest.raises(RuntimeError, match="provision_clinician exited 1"):
        e2e.provision_clinician(stack, "clin-x@test.invalid", "+15555550100")
    assert seen[0][:6] == ["exec", "-T", "user-service", "/app/docker/entrypoint.sh", "python", "-m"]


# --------------------------------------------------------------------------------------------- the chat clients (WS-05.11)

CHAT_USER = e2e.TestUser(id=UUID("11111111-1111-4111-8111-111111111111"), email="user-1@test.invalid", password="p",
                         access_token="header.synthetic-token.signature")
WS_SESSION = "22222222-2222-4222-8222-222222222222"
CONNECTED = {"type": "connected", "thread_id": "t"}
REPLY = {"type": "chat.response", "content": "the reply text"}


class _ChatStack:
    """Records the edge request and answers it."""

    def __init__(self, status=200, body=None):
        self.answer, self.sent = httpx.Response(status, json=body), None

    async def edge(self, method, path, **request):
        self.sent = (method, path, request)
        return self.answer


async def test_mvp_039_chat_rest_sends_the_if12_body_and_returns_the_answer():
    stack = _ChatStack(body={"response": "r", "thread_id": "t"})
    assert await e2e.chat_rest(stack, CHAT_USER, "hello") == {"response": "r", "thread_id": "t"}
    assert stack.sent == ("POST", "/api/v1/orchestrator/chat", {"token": CHAT_USER.access_token, "json": {"message": "hello"}})
    await e2e.chat_rest(stack, CHAT_USER, "hello", thread_id="t")
    assert stack.sent[2]["json"] == {"message": "hello", "thread_id": "t"}


@pytest.mark.parametrize("status", [404, 422, 503])
async def test_mvp_039_chat_rest_refuses_another_status_without_showing_the_body(status):
    with pytest.raises(AssertionError, match=f"chat: HTTP {status}") as failed:
        await e2e.chat_rest(_ChatStack(status, {"message": "what the user wrote"}), CHAT_USER, "hello")
    assert "what the user wrote" not in str(failed.value)


CONSENTS = ["terms_of_service", "privacy_policy", "data_processing", "ai_companion_disclosure", "age_18_or_older"]


class _AccountStack:
    """The auth site for make_user. Each login gives a token of its own; ``consent`` is the answer to a consent."""

    def __init__(self, consent=201, profile="dev"):
        self.consent, self.sent, self.tokens = consent, [], []
        self.config = SimpleNamespace(profile=profile, env_file=Path("no-such-e2e.env"))

    def _edge_sync(self, method, path, *, site="api", json=None, token=None):
        self.sent.append((method, site, path.rsplit("/", 1)[-1], json if path.endswith("/consent") else None, token))
        if path == "/api/v1/auth/register":
            return httpx.Response(202)
        if path == "/api/v1/auth/login":
            claims = base64.urlsafe_b64encode(b'{"sub": "%s"}' % str(CHAT_USER.id).encode()).decode().rstrip("=")
            self.tokens.append(f"h{len(self.tokens)}.{claims}.s")
            return httpx.Response(200, json={"access_token": self.tokens[-1]})
        assert path == "/api/v1/users/me/consent"
        return httpx.Response(self.consent, json={"detail": "what the server says"})

    async def edge(self, method, path, **request):
        return self._edge_sync(method, path, **request)


async def test_mvp_100_make_user_gives_the_required_consents_and_logs_in_after_them():
    """Chat reads the consents from the token, and a token knows only those that were given before it was issued."""
    stack = _AccountStack()
    user = await e2e.make_user(stack, verified=False)
    first, second = stack.tokens
    assert stack.sent == [
        ("POST", "auth", "register", None, None), ("POST", "auth", "login", None, None),
        *(("POST", "auth", "consent", {"consent_type": kind, "granted": True, "version": "1.0"}, first) for kind in CONSENTS),
        ("POST", "auth", "login", None, None),
    ]
    assert user.access_token == second and user.id == CHAT_USER.id


async def test_mvp_100_make_user_can_leave_the_consents_out():
    stack = _AccountStack()
    user = await e2e.make_user(stack, verified=False, consents=False)
    assert [sent[2] for sent in stack.sent] == ["register", "login"] and [user.access_token] == stack.tokens


@pytest.mark.parametrize("profile", ["dev", "strict"])
async def test_ws14_f7_make_user_has_an_operator_admit_the_address_first_in_strict(monkeypatch, profile):
    """Strict gives an account only to an address on the list, and dev has no list."""
    stack, ran = _AccountStack(profile=profile), []

    def _exec(config, args, *, input=None, **_):
        ran.append((list(args), input, len(stack.sent)))
        return subprocess.CompletedProcess(args, 0, "line=1 number=1 result=admitted account=none\n", "")

    monkeypatch.setattr(e2e, "_compose", _exec)
    user = await e2e.make_user(stack, verified=False, consents=False)
    command = ["exec", "-T", "user-service", "/app/docker/entrypoint.sh", "python", "-m", "scripts.admissions", "admit",
               "--addresses", "-", "--operator", "e2e"]
    assert ran == ([(command, f"{user.email}\n", 0)] if profile == "strict" else [])


async def test_make_user_takes_an_address_that_was_admitted_before(monkeypatch):
    """One admission starts a program in a container (seconds); a suite with a thousand users admits them all at once."""
    monkeypatch.setattr(e2e, "_compose", lambda *_, **__: pytest.fail("a second admission"))
    user = await e2e.make_user(_AccountStack(profile="strict"), verified=False, consents=False, admitted="user-1@test.invalid")
    assert user.email == "user-1@test.invalid"


def test_ws14_f7_an_address_that_cannot_be_admitted_stops_the_test_without_naming_it(monkeypatch):
    monkeypatch.setattr(e2e, "_compose", lambda *_, **__: subprocess.CompletedProcess([], 2, "", "admissions: line 1 is bad"))
    with pytest.raises(RuntimeError, match="scripts.admissions exited 2") as failed:
        e2e.admit(_AccountStack(profile="strict"), "user-1@test.invalid")
    assert "user-1" not in str(failed.value)


@pytest.mark.parametrize("status", [200, 400, 401, 503])
async def test_mvp_100_a_consent_that_is_not_recorded_stops_make_user(status):
    stack = _AccountStack(consent=status)
    with pytest.raises(e2e_manifest.HopFailure, match=f"consent: HTTP {status}") as failed:
        await e2e.make_user(stack, verified=False)
    assert failed.value.hop == "consents" and "what the server says" not in str(failed.value)
    assert len(stack.tokens) == 1


def test_mvp_100_make_user_gives_exactly_the_consents_that_user_service_requires():
    spec = importlib.util.spec_from_file_location(
        "user_service_value_objects", REPO / "services" / "user-service" / "src" / "domain" / "value_objects.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    assert list(e2e.REQUIRED_CONSENTS) == [kind.value for kind in module.REQUIRED_CONSENTS] == CONSENTS


class _WsServer:
    """A WebSocket server that says ``greeting``, then answers each client frame with ``replies``; an int closes."""

    def __init__(self, *replies, greeting=CONNECTED):
        self.replies, self.greeting, self.received, self.request = replies, greeting, [], None

    async def _serve(self, socket):
        self.request = socket.request
        if self.greeting is not None:
            await socket.send(json.dumps(self.greeting))
        async for raw in socket:
            self.received.append(json.loads(raw))
            for reply in self.replies:
                if isinstance(reply, int):
                    await socket.close(reply)
                else:
                    await socket.send(json.dumps(reply))

    async def __aenter__(self):
        self._server = await websockets.serve(self._serve, "127.0.0.1", 0, subprotocols=["solace.v1"])
        self.edge_url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *_):
        self._server.close()
        await self._server.wait_closed()


async def test_mvp_039_ws_client_offers_the_token_as_a_subprotocol_and_reads_connected_first(monkeypatch):
    for name in ("http_proxy", "https_proxy", "all_proxy", "ws_proxy"):      # the edge is on loopback
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    async with _WsServer(REPLY) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        assert ws.thread_id == "t"
        await ws.send_chat("hello")
        assert await ws.recv_typed("chat.response", 5) == REPLY
        await ws.send_chat("hello", thread_id="other")
        await ws.send({"type": "bogus"})
        await ws.recv_typed("chat.response", 5)
        await ws.recv_typed("chat.response", 5)
    assert server.request.path == f"/api/v1/orchestrator/ws/{WS_SESSION}"    # no token in the URL
    assert server.request.headers["Sec-WebSocket-Protocol"] == f"solace.v1, bearer.{CHAT_USER.access_token}"
    assert server.received == [{"type": "chat.message", "content": "hello"},
                               {"type": "chat.message", "content": "hello", "thread_id": "other"}, {"type": "bogus"}]


async def test_mvp_039_ws_client_names_the_frames_it_passed_over():
    alert = {"type": "safety.alert", "level": "HIGH"}
    async with _WsServer(alert, REPLY) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        await ws.send_chat("hello")
        await ws.recv_typed("chat.response", 5)
        assert ws.skipped == ["safety.alert"]
        await ws.send_chat("hello")
        await ws.recv_typed("safety.alert", 5)
        assert ws.skipped == []                      # of the last call only


async def test_mvp_039_ws_client_timeout_shows_frame_types_and_no_text():
    async with _WsServer(REPLY) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        await ws.send_chat("hello")
        with pytest.raises(TimeoutError, match=r"no 'error' frame within 0.3s \(got: \['chat.response'\]\)"):
            await ws.recv_typed("error", 0.3)


async def test_mvp_039_ws_client_reports_the_close_code():
    async with _WsServer(4403) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        await ws.send_chat("hello")
        with pytest.raises(ConnectionError, match="closed the socket with 4403"):
            await ws.recv_typed("chat.response", 5)
    async with _WsServer(REPLY, 4403) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        await ws.send_chat("hello")
        assert await ws.closed(5) == 4403
    async with _WsServer(REPLY) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        with pytest.raises(TimeoutError, match="still open after 0.2s"):
            await ws.closed(0.2)


async def test_mvp_039_ws_client_names_the_frames_that_came_before_the_close():
    alert = {"type": "safety.alert", "level": "HIGH"}
    async with _WsServer(alert, REPLY, 4403) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        await ws.send_chat("hello")
        await ws.recv_typed("chat.response", 5)
        assert await ws.closed(5) == 4403
        assert ws.skipped == []                      # of the last call only
    async with _WsServer(alert, REPLY, 4403) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        await ws.send_chat("hello")
        assert await ws.closed(5) == 4403
        assert ws.skipped == ["safety.alert", "chat.response"]
    async with _WsServer(REPLY) as server, e2e.WsClient(server, CHAT_USER, WS_SESSION) as ws:
        await ws.send_chat("hello")
        with pytest.raises(TimeoutError, match=r"still open after 0.3s \(got: \['chat.response'\]\)"):
            await ws.closed(0.3)


async def test_mvp_039_ws_client_wants_connected_as_the_first_frame():
    async with _WsServer(greeting=REPLY) as server:
        with pytest.raises(AssertionError, match="first frame is 'chat.response', not 'connected'"):
            async with e2e.WsClient(server, CHAT_USER, WS_SESSION):
                pass


async def test_mvp_039_ws_client_never_shows_the_token_when_the_handshake_fails():
    async def refuse(connection, request):
        return connection.respond(403, "refused")

    async with websockets.serve(lambda socket: asyncio.sleep(0), "127.0.0.1", 0, process_request=refuse) as server:
        stack = SimpleNamespace(edge_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        client = e2e.WsClient(stack, CHAT_USER, WS_SESSION)
        with pytest.raises(websockets.InvalidStatus, match="HTTP 403") as failed:
            async with client:
                pass
    shown = str(failed.getrepr(style="long", funcargs=True)) + repr(vars(client))
    assert "InvalidStatus" in shown and "synthetic-token" not in shown


# --------------------------------------------------------------------------- privacy helpers (WS-05.15)

REQUEST_ID = "7f0b7c0e-5a51-4a7e-9f0b-3f6f0c2f1a11"
OTHER_ID = "11111111-2222-4333-8444-555555555555"


class _Edge:
    """The edge: answers by method and path, and keeps what was sent."""

    config = None

    def __init__(self, **answers):
        self.sent, self.answers = [], answers

    async def edge(self, method, path, **kwargs):
        self.sent.append((method, path, kwargs))
        status, body = self.answers[method.lower()]
        return httpx.Response(status, json=body)


def _runs(monkeypatch, *outcomes):
    """Every compose call gives the next of ``outcomes`` (return code, stdout, stderr), the last one for ever."""
    ran, left = [], list(outcomes)

    def compose(config, args, *, check=True, timeout=0.0, input=None):
        ran.append((list(args), input))
        code, stdout, stderr = left.pop(0) if len(left) > 1 else left[0]
        if check and code:
            raise e2e.ComposeError(f"exited {code}")
        return subprocess.CompletedProcess(args, code, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(e2e, "_compose", compose)
    return ran


STACK = SimpleNamespace(config=SimpleNamespace(env_file=Path("no-such-e2e.env")))


async def test_mvp_039_delete_account_proves_the_password_and_sends_the_reauth_token():
    stack = _Edge(post=(200, {"reauth_token": "step-up"}), delete=(202, {"erasure_request_id": REQUEST_ID}))
    assert await e2e.delete_account(stack, CHAT_USER) == UUID(REQUEST_ID)
    assert stack.sent == [
        ("POST", "/api/v1/auth/reauth", {"site": "auth", "token": CHAT_USER.access_token,
                                         "json": {"password": CHAT_USER.password, "purpose": "account_delete"}}),
        ("DELETE", "/api/v1/users/me", {"site": "auth", "token": CHAT_USER.access_token,
                                        "headers": {"X-Reauth-Token": "step-up"}})]


async def test_mvp_039_the_reauth_token_is_not_shown():
    token = await e2e.reauth(_Edge(post=(200, {"reauth_token": "step-up"})), CHAT_USER)
    assert token == "step-up" and "step-up" not in repr(token)


@pytest.mark.parametrize("answer", [(204, {}), (200, {"erasure_request_id": REQUEST_ID}), (503, {}),
                                    (202, {"erasure_request_id": None})])
async def test_mvp_039_a_deletion_without_an_erasure_request_is_no_deletion(answer):
    with pytest.raises(AssertionError, match="delete account"):
        await e2e.delete_account(_Edge(post=(200, {"reauth_token": "step-up"}), delete=answer), CHAT_USER)


async def test_mvp_039_the_erasure_status_is_read_as_the_admin():
    stack = _Edge(get=(200, {"status": "fanout"}))
    assert await e2e.erasure_status(stack, CHAT_USER, UUID(REQUEST_ID)) == {"status": "fanout"}
    assert stack.sent == [("GET", f"/api/v1/admin/erasure-requests/{REQUEST_ID}",
                           {"site": "auth", "token": CHAT_USER.access_token})]


def test_mvp_039_redis_keys_reads_the_password_inside_the_container(monkeypatch):
    ran = _runs(monkeypatch, (0, "session:1\nsession:2\n\n", ""))
    assert e2e.redis_keys(STACK, "*x*") == ["session:1", "session:2"]
    [(args, _)] = ran
    assert args[:4] == ["exec", "-T", "redis", "sh"] and args[-1] == "*x*"
    assert "REDIS_PASSWORD_FILE" in args[5] and "PONG" in args[5]        # a refused password must not read as "no keys"


def test_mvp_039_redis_keys_fails_when_redis_does_not_answer(monkeypatch):
    _runs(monkeypatch, (1, "", "NOAUTH"))
    with pytest.raises(e2e.ComposeError):
        e2e.redis_keys(STACK, "*")


def test_mvp_039_redis_keys_holding_looks_into_the_values_and_reads_the_password_inside(monkeypatch):
    ran = _runs(monkeypatch, (0, "session:1\nseen:7\nsession:1\n\n", ""))          # SCAN may name a key twice
    assert e2e.redis_keys_holding(STACK, ["one", "two"]) == ["seen:7", "session:1"]
    [(args, _)] = ran
    assert args[:4] == ["exec", "-T", "redis", "sh"] and args[-2:] == ["one", "two"] and "SCAN" in args[-3]
    assert "REDIS_PASSWORD_FILE" in args[5] and "PONG" in args[5] and "redis-cli -e" in args[5]


def test_mvp_039_redis_keys_holding_fails_when_redis_does_not_answer(monkeypatch):
    _runs(monkeypatch, (1, "", "NOAUTH"))
    with pytest.raises(e2e.ComposeError):
        e2e.redis_keys_holding(STACK, ["one"])


def _unsigned(**claims) -> str:
    return f"h.{base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip('=')}.s"


@pytest.mark.parametrize("token,session", [
    (_unsigned(sub=OTHER_ID, sid=REQUEST_ID), UUID(REQUEST_ID)), (_unsigned(sub=OTHER_ID), None),
    (_unsigned(sid="seven"), None), ("no token", None)], ids=["sid", "no sid", "no id", "no token"])
def test_mvp_039_the_session_of_a_token_is_its_sid(token, session):
    assert e2e.token_session_id(token) == session


def test_mvp_039_sql_as_app_reads_as_the_app_role_and_the_user(monkeypatch):
    ran = _runs(monkeypatch, (0, '[{"n": 1}]\n', ""))
    assert e2e.sql_as_app(STACK, UUID(OTHER_ID), "SELECT count(*) AS n FROM t WHERE x = :'p1'", "v") == [{"n": 1}]
    [(args, script)] = ran
    assert args[:4] == ["exec", "-T", "postgres", "psql"]
    assert "p1=v" in args and f"app_user={OTHER_ID}" in args
    assert script.split(";\n")[:4] == ["BEGIN", "SET LOCAL ROLE solace_app", "SET LOCAL app.current_user_id = :'app_user'",
                                       "WITH t AS (SELECT count(*) AS n FROM t WHERE x = :'p1') "
                                       "SELECT coalesce(json_agg(t), '[]'::json) FROM t"]


def test_mvp_039_sql_script_runs_every_statement_in_one_transaction(monkeypatch):
    ran = _runs(monkeypatch, (0, "", ""))
    e2e.sql_script(STACK, "DROP RULE a ON t; UPDATE t SET x = :'p1';", "v")
    [(args, script)] = ran
    assert "p1=v" in args and script == "BEGIN;\nDROP RULE a ON t; UPDATE t SET x = :'p1';\nCOMMIT;\n"


@pytest.mark.parametrize("run", [lambda: e2e.sql_script(STACK, "SELECT 1"), lambda: e2e.sql_as_app(STACK, OTHER_ID, "SELECT 1")])
def test_mvp_039_failed_sql_is_an_error(monkeypatch, run):
    _runs(monkeypatch, (3, "", "ERROR: no"))
    with pytest.raises(RuntimeError, match="psql exited 3"):
        run()


@pytest.mark.parametrize(("code", "ok", "bad"), [(0, True, None), (1, False, 7)])
def test_mvp_039_audit_verify_joins_the_last_lines_of_both_streams(monkeypatch, code, ok, bad):
    # WS-09.12: the result is the last line of stdout, why is the last line of stderr
    ran = _runs(monkeypatch, (code, f'a log line\n{json.dumps({"ok": ok, "first_bad_seq": bad})}\n',
                              '{"event": "started"}\n{"event": "audit_chain_verify_cli", "reason": "r", "checked": 9}\n'))
    result = e2e.audit_verify(STACK)
    assert (result["ok"], result["first_bad_seq"], result["reason"], result["checked"]) == (ok, bad, "r", 9)
    [(args, _)] = ran
    assert args == ["exec", "-T", "user-service", "/app/docker/entrypoint.sh", "python", "-m",
                    "solace_security.audit_runtime", "verify"]


def test_mvp_039_audit_verify_can_expect_an_earlier_tip(monkeypatch):
    ran = _runs(monkeypatch, (0, '{"ok": true, "first_bad_seq": null}\n', '{"checked": 9}\n'))
    e2e.audit_verify(STACK, expect_tip=(7, "ab" * 32))
    [(args, _)] = ran
    assert args[-3:] == ["verify", "--expect-tip", f"7:{'ab' * 32}"]


@pytest.mark.parametrize(("code", "stdout"), [(1, ""), (127, "no such command\n"), (1, '{"ok": true, "first_bad_seq": null}\n'),
                                              (0, '{"ok": false, "first_bad_seq": 1}\n')])
def test_mvp_039_audit_verify_never_reads_a_broken_run_as_a_result(monkeypatch, code, stdout):
    _runs(monkeypatch, (code, stdout, "boom"))
    with pytest.raises(e2e.ComposeError, match="audit verify"):
        e2e.audit_verify(STACK)


def test_mvp_039_the_crisis_pseudonym_is_computed_in_the_container(monkeypatch):
    ran = _runs(monkeypatch, (0, f"a log line\n{REQUEST_ID}\n", ""))
    assert e2e.crisis_pseudonym(STACK, UUID(OTHER_ID)) == UUID(REQUEST_ID)
    [(args, _)] = ran
    assert args[:6] == ["exec", "-T", "notification-service", "/app/docker/entrypoint.sh", "python", "-c"]
    assert args[-1] == OTHER_ID


# --------------------------------------------------------------------- the stored name of a chat thread (WS-05.F4)

THREADS = [str(UUID(int=1)), "a thread: \u00e9 '\""]


def test_mvp_039_checkpoint_keys_are_those_of_the_service(monkeypatch, tmp_path):
    """The script of the helper runs here as it does in the container; only the keys and the salt of the run are made up."""
    from services.orchestrator_service.src.langgraph.checkpointer import checkpoint_key
    from solace_security.phi_codec import PHICodec
    keys = {"ENCRYPTION_MASTER_KEY": (b"k" * 32).hex(), "ENCRYPTION_SEARCH_HASH_SALT": "s" * 32}
    ran = []

    def in_the_container(config, args, *, check=True, timeout=0.0, input=None):
        ran.append(list(args))
        assert args[:5] == ["exec", "-T", "orchestrator-service", "/app/docker/entrypoint.sh", "python"]
        env = {**{name: value for name, value in os.environ.items() if not name.startswith("ENCRYPTION_")}, **keys,
               "ENCRYPTION_KEY_ID": "t1", "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "src")])}
        return subprocess.run([sys.executable, *args[5:]], capture_output=True, text=True, env=env, cwd=tmp_path,  # noqa: S603
                              check=True)

    monkeypatch.setattr(e2e, "_compose", in_the_container)
    made = e2e.checkpoint_keys(STACK, UUID(OTHER_ID), THREADS)
    codec = PHICodec(active_key_id="t1", keys={"t1": b"k" * 32}, search_salt=b"s" * 32, allow_plaintext=False)
    assert made == [checkpoint_key(codec, OTHER_ID, thread_id) for thread_id in THREADS]
    assert len(ran) == 1 and not any(secret in str(ran) for secret in keys.values())


_A, _B, _C = "a" * 64, "b" * 64, "c" * 64


@pytest.mark.parametrize("printed", [
    f'["{_A}:{_B}"]', f'["{_A}:{_B}", "{THREADS[0]}"]', f'["{_A}:{_B}", "{_C}:{_B}"]', f'["{_A}:{_B}", "{_A}:{_B}"]',
    f'["{_A}:{_B}", "{_A[:63]}:{_C}"]', f'["{_A}:{_B}", null]', "7", "", "no list"],
    ids=["one short", "a raw id", "two users", "one key twice", "cut", "null", "a number", "nothing", "a log line"])
def test_mvp_039_what_is_no_key_for_each_thread_is_an_error(monkeypatch, printed):
    """Something else than the stored name finds no row, which would read as an erasure."""
    _runs(monkeypatch, (0, f"a log line\n{printed}\n", ""))
    with pytest.raises(e2e.ComposeError, match="orchestrator-service gave no checkpoint key"):
        e2e.checkpoint_keys(STACK, UUID(OTHER_ID), THREADS)


SEED_CRISIS = "a crisis message"


class _SeedStack:
    """The services, as far as the seed asks them. ``refuse``: the status of the calls whose path holds the key."""

    config = STACK.config

    def __init__(self, **refuse):
        self.calls, self.refuse = [], refuse

    def call(self, service, method, path, *, json=None, headers=None, timeout=10.0):
        assert headers == {"Authorization": f"Bearer {CHAT_USER.access_token}"}
        assert json.get("user_id", str(CHAT_USER.id)) == str(CHAT_USER.id)
        self.calls.append((service, path))
        status = next((code for part, code in self.refuse.items() if part in path.replace("-", "_")), 200)
        return e2e.HttpResult(status, {"session_id": f"{service}-{len(self.calls)}"}, "")

    async def edge(self, method, path, *, token, json, site="api"):
        self.calls.append(("edge", path))
        crisis = {"level": "HIGH"} if json.get("message") == SEED_CRISIS else None
        return httpx.Response(200, json={"thread_id": "th", "session_id": "chat", "crisis": crisis})


@pytest.fixture
def seeded(monkeypatch):
    monkeypatch.setattr(e2e, "crisis_episodes", lambda stack, user_id, timeout: [{"alert_id": REQUEST_ID}])
    return _runs(monkeypatch, (0, "200\n", ""))


async def test_mvp_039_the_seed_reaches_every_store_and_names_what_it_made(seeded):
    stack = _SeedStack()
    seed = await e2e.seed_user_everywhere(stack, CHAT_USER, crisis_text=SEED_CRISIS)
    assert {service for service, _ in stack.calls} == {"edge", "memory-service", "therapy-service", "diagnosis-service"}
    assert seed["thread_id"] == "th" and seed["alert_id"] == REQUEST_ID and seed["refused"] == []
    assert set(seed["sessions"]) == {"chat", "memory", "therapy", "therapy_ended", "diagnosis", "diagnosis_ended"}
    assert len(set(seed["sessions"].values())) == 6
    [(args, _)] = seeded             # personality takes services only, so the orchestrator asks, with its own token
    assert args[:6] == ["exec", "-T", "orchestrator-service", "/app/docker/entrypoint.sh", "python", "-c"]
    assert args[-1] == str(CHAT_USER.id)


async def test_mvp_039_a_session_that_cannot_be_ended_is_reported_and_the_seed_goes_on(seeded):
    seed = await e2e.seed_user_everywhere(_SeedStack(end=500), CHAT_USER, crisis_text=SEED_CRISIS)
    assert seed["refused"] == ["therapy-service: HTTP 500", "diagnosis-service: HTTP 500"]


@pytest.mark.parametrize("path", ["session/start", "sessions/start", "store", "assess"])
async def test_mvp_039_a_seed_call_that_fails_is_an_error(seeded, path):
    with pytest.raises(AssertionError, match="HTTP 503"):
        await e2e.seed_user_everywhere(_SeedStack(**{path: 503}), CHAT_USER, crisis_text=SEED_CRISIS)


async def test_mvp_039_a_personality_profile_that_cannot_be_made_is_an_error(monkeypatch):
    monkeypatch.setattr(e2e, "crisis_episodes", lambda *_, **__: [{"alert_id": REQUEST_ID}])
    _runs(monkeypatch, (0, "422\n", ""))
    with pytest.raises(AssertionError, match="personality-service: HTTP 422"):
        await e2e.seed_user_everywhere(_SeedStack(), CHAT_USER, crisis_text=SEED_CRISIS)


async def test_mvp_039_a_seed_without_a_crisis_episode_is_an_error(monkeypatch):
    monkeypatch.setattr(e2e, "crisis_episodes", lambda *_, **__: [])
    _runs(monkeypatch, (0, "200\n", ""))
    with pytest.raises(AssertionError, match="0 crisis episodes"):
        await e2e.seed_user_everywhere(_SeedStack(), CHAT_USER, crisis_text=SEED_CRISIS)


# --------------------------------------------------------------------------- consents and Google sign-in (WS-05.16)


async def test_mvp_039_give_consents_records_those_that_are_named():
    stack = _AccountStack()
    await e2e.give_consents(stack, "tok", ["data_processing"])
    assert stack.sent == [("POST", "auth", "consent",
                           {"consent_type": "data_processing", "granted": True, "version": "1.0"}, "tok")]


async def test_mvp_039_a_consent_can_be_withdrawn():
    stack = _AccountStack()
    await e2e.give_consents(stack, "tok", ["data_processing"], granted=False)
    assert [sent[3]["granted"] for sent in stack.sent] == [False]


TOKENS = {"access_token": "first-one", "refresh_token": "second-one"}


async def test_mvp_039_sign_in_gives_both_tokens_and_shows_neither():
    stack = _AccountStack()
    stack._edge_sync = lambda *_, **__: httpx.Response(200, json={**TOKENS, "expires_in": 900})
    tokens = await e2e.sign_in(stack, CHAT_USER)
    assert tokens == TOKENS and "-one" not in repr(tokens)


async def test_mvp_039_a_refresh_gives_the_next_pair():
    stack = _Edge(post=(200, TOKENS))
    assert await e2e.refresh_tokens(stack, "old") == TOKENS
    assert stack.sent == [("POST", "/api/v1/auth/refresh", {"site": "auth", "json": {"refresh_token": "old"}})]
    with pytest.raises(AssertionError, match="refresh: HTTP 401"):
        await e2e.refresh_tokens(_Edge(post=(401, {})), "old")


async def test_mvp_039_a_socket_that_is_refused_gives_its_frames_and_its_close_code():
    async def refuse(socket):
        await socket.send(json.dumps({"type": "error", "code": "CONSENT_REQUIRED"}))
        await socket.close(4403)

    async with websockets.serve(refuse, "127.0.0.1", 0, subprotocols=["solace.v1"]) as server:
        stack = SimpleNamespace(edge_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        assert await e2e.ws_refusal(stack, CHAT_USER, WS_SESSION, 5.0) == (
            [{"type": "error", "code": "CONSENT_REQUIRED"}], 4403)


async def test_mvp_039_a_socket_that_is_not_refused_is_an_error():
    async with _WsServer() as server:
        with pytest.raises(TimeoutError, match=r"still open after 0.2s \(got: \['connected'\]\)"):
            await e2e.ws_refusal(server, CHAT_USER, WS_SESSION, 0.2)


APP_URL = "http://app.e2e.invalid/signed-in"
CALLBACK_URL = "http://auth.e2e.invalid/api/v1/auth/oauth/google/callback"


class _GoogleStack:
    """user-service and stub-oidc, as far as one Google sign-in needs them. ``ran`` holds the calls into the stub."""

    config = SimpleNamespace(env_file=Path("no-such-e2e.env"))

    def __init__(self, monkeypatch, **answers):
        self.sent, self.ran = [], []
        self.answers = {"start": (302, "http://stub-oidc:8090/authorize?state=st-1&scope=openid"),
                        "authorize": (302, f"{CALLBACK_URL}?code=g-code&state=st-1"),
                        "callback": (302, f"{APP_URL}?code=one-time"), "exchange": 200, "identity": 200, **answers}
        monkeypatch.setattr(e2e, "_compose", self._compose)

    async def edge(self, method, path, **request):
        self.sent.append((method, path, request))
        step = urlsplit(path).path.rsplit("/", 1)[-1]
        if step == "exchange":
            return httpx.Response(self.answers[step], json={"access_token": "acc", "refresh_token": "ref"})
        status, location = self.answers[step]
        headers = {"location": location, "set-cookie": "solace_oauth_state=browser-1; HttpOnly; Path=/api; SameSite=lax"}
        return httpx.Response(status, headers=headers if status == 302 else {})

    def _compose(self, config, args, *, check=True, timeout=0.0, input=None):
        assert args[:3] == ["exec", "-T", "stub-oidc"]
        payload = json.loads(base64.b64decode(args[-1]))
        self.ran.append(payload)
        if payload["url"].endswith("/__control/identity"):
            reply = {"status": self.answers["identity"], "body": ""}
        else:
            status, location = self.answers["authorize"]
            reply = {"status": status, "body": "", "location": location}
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(reply) + "\n", stderr="")


def test_mvp_039_oidc_identity_is_set_from_inside_the_stub(monkeypatch):
    stack = _GoogleStack(monkeypatch)
    e2e.oidc_identity(stack, "g-1", "user-1@test.invalid", False)
    [call] = stack.ran
    assert (call["method"], call["url"]) == ("POST", "http://127.0.0.1:8090/__control/identity")
    assert json.loads(base64.b64decode(call["body"])) == {
        "sub": "g-1", "email": "user-1@test.invalid", "email_verified": False}


def test_mvp_039_an_identity_that_the_stub_refuses_is_an_error(monkeypatch):
    with pytest.raises(AssertionError, match="stub-oidc identity: HTTP 422"):
        e2e.oidc_identity(_GoogleStack(monkeypatch, identity=422), "g-1", "user-1@test.invalid", True)


async def test_mvp_039_google_sign_in_goes_as_a_browser_does(monkeypatch):
    stack = _GoogleStack(monkeypatch)
    assert await e2e.google_sign_in(stack, redirect_uri=APP_URL) == {"access_token": "acc", "refresh_token": "ref"}
    path = "/api/v1/auth/oauth/google"
    assert stack.sent == [
        ("GET", f"{path}/start?{urlencode({'redirect_uri': APP_URL})}", {"site": "auth"}),
        ("GET", f"{path}/callback?code=g-code&state=st-1", {"site": "auth",
                                                            "headers": {"Cookie": "solace_oauth_state=browser-1"}}),
        ("POST", f"{path}/exchange", {"site": "auth", "json": {"code": "one-time"}})]
    assert [call["url"] for call in stack.ran] == ["http://127.0.0.1:8090/authorize?state=st-1&scope=openid"]


async def test_mvp_039_a_google_sign_in_that_is_limited_is_an_error_at_once(monkeypatch):
    """The overlay raises the limit of the Google routes (WS-05.F4), so the harness hides no 429 behind a wait."""
    stack, asked = _GoogleStack(monkeypatch), []

    async def limited(method, path, **request):
        asked.append(path)
        return httpx.Response(429, headers={"retry-after": "7", "x-ratelimit-remaining": "0"})

    async def sleep(seconds):
        raise AssertionError(f"the harness waits {seconds} s")

    stack.edge = limited
    monkeypatch.setattr(e2e.asyncio, "sleep", sleep)
    with pytest.raises(AssertionError, match="google start: HTTP 429"):
        await e2e.google_return(stack, redirect_uri=APP_URL)
    assert len(asked) == 1


@pytest.mark.parametrize("location", [
    "https://accounts.google.com/o/oauth2/v2/auth?state=st-1", "http://stub-oidc:8090.evil.invalid/authorize?state=st-1",
    "http://stub-oidc:8090@evil.invalid/authorize?state=st-1", "https://stub-oidc:8090/authorize?state=st-1",
    "http://stub-oidc:8090/token?state=st-1", "/authorize?state=st-1"])
async def test_mvp_039_google_sign_in_follows_nobody_but_the_stub(monkeypatch, location):
    stack = _GoogleStack(monkeypatch, start=(302, location))
    with pytest.raises(AssertionError, match="does not go to stub-oidc") as failed:
        await e2e.google_return(stack, redirect_uri=APP_URL)
    assert stack.ran == [] and "st-1" not in str(failed.value)


@pytest.mark.parametrize("answers,problem", [
    ({"start": (404, "")}, "google start: HTTP 404"), ({"authorize": (400, None)}, "stub-oidc authorize: HTTP 400"),
    ({"authorize": (302, "http://evil.invalid/callback?code=g-code&state=st-1")}, "not the registered callback"),
    ({"callback": (400, "")}, "google callback: HTTP 400"),
    ({"callback": (302, "http://evil.invalid/signed-in?code=one-time")}, "not at the app's address"),
    ({"callback": (302, f"{APP_URL}#code=one-time")}, "not at the app's address"),
    ({"callback": (302, f"{APP_URL}?error=account_link_required&link_code=secret-link")}, "account_link_required"),
    ({"exchange": 400}, "google exchange: HTTP 400")])
async def test_mvp_039_google_sign_in_names_the_step_that_fails_and_shows_no_code(monkeypatch, answers, problem):
    with pytest.raises(AssertionError, match=problem) as failed:
        await e2e.google_sign_in(_GoogleStack(monkeypatch, **answers), redirect_uri=APP_URL)
    shown = str(failed.getrepr(style="long", funcargs=True))
    for secret in ("g-code", "one-time", "secret-link", "browser-1"):
        assert secret not in str(failed.value)
        assert f"'{secret}'" not in shown


async def test_mvp_039_the_answer_of_a_sign_in_that_does_not_end_in_a_code_can_be_read(monkeypatch):
    stack = _GoogleStack(monkeypatch, callback=(302, f"{APP_URL}?error=account_link_required&link_code=secret-link"))
    answer = await e2e.google_answer(stack, redirect_uri=APP_URL)
    assert answer == {"error": "account_link_required", "link_code": "secret-link"} and "secret-link" not in repr(answer)


def test_mvp_039_the_names_of_the_google_sign_in_are_those_of_the_stack():
    overlay = _overlay()["services"]
    user = overlay["user-service"]["environment"]
    assert user["GOOGLE_OAUTH_AUTHORIZE_URL"] == f"{e2e.OIDC_ORIGIN}/authorize"
    assert user["GOOGLE_OAUTH_REDIRECT_URI"] == e2e.GOOGLE_CALLBACK_URL == overlay["stub-oidc"]["environment"]["STUB_OIDC_REDIRECT_URIS"]
    assert e2e.APP_RETURN_URL.startswith(user["OAUTH_ALLOWED_REDIRECT_ORIGINS"] + "/")
    source = (REPO / "services" / "user-service" / "src" / "oauth.py").read_text(encoding="utf-8")
    assert f'OAUTH_STATE_COOKIE = "{e2e.OAUTH_STATE_COOKIE}"' in source


# ------------------------------------------------------------------------------------- the second factor (WS-05.18a)

TOTP_SECRET = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"  # noqa: S105 - the test secret of RFC 6238
MFA = "/api/v1/auth/mfa/"


class _MfaStack:
    """The auth site of one account, checking the codes as user-service does: in the window, and each step once."""

    config = SimpleNamespace(env_file=Path("no-such-e2e.env"))

    def __init__(self, *, enrolled=False, asks=True, limited=0, retry_after=7, full=()):
        self.enrolled, self.asks, self.limited, self.used, self.sent = enrolled, asks, limited, 0, []
        self.retry_after, self.full = retry_after, list(full)  # full: the routes that answer 429 once

    def _code_works(self, code):
        now = int(time.time() // 30)
        step = next((s for s in (now - 1, now, now + 1) if pyotp.TOTP(TOTP_SECRET).generate_otp(s) == code), 0)
        if step <= self.used:
            return False
        self.used = step
        return True

    def _edge_sync(self, method, path, *, site="api", json=None, token=None, headers=None):
        assert (method, site) == ("POST", "auth")
        self.sent.append((path.removeprefix("/api/v1/"), token, headers))
        tokens = {**TOKENS, "recovery_codes": ["abcde-fghij"]}
        if path == "/api/v1/auth/login":
            step = {"mfa_required": True, "mfa_token": "m"} if self.enrolled else {
                "mfa_enrollment_required": True, "enrollment_token": "e"}
            return httpx.Response(200, json=step if self.asks else TOKENS)
        if path == "/api/v1/users/account-setup":
            return httpx.Response(204)
        if (path.startswith(MFA) and self.limited) or path in self.full:
            if path in self.full:
                self.full.remove(path)
            else:
                self.limited -= 1
            return httpx.Response(429, headers={"Retry-After": str(self.retry_after)})
        if path == MFA + "enroll/start":
            return httpx.Response(200, json={"secret": TOTP_SECRET, "otpauth_uri": "otpauth://totp/x"})
        if path == "/api/v1/auth/reauth" and "password" in json:
            return httpx.Response(400 if self.enrolled else 200, json={"reauth_token": f"for {json['purpose']}"})
        if not self._code_works(json["code"]):
            return httpx.Response(401, json={"error": {"code": "MFA_INVALID"}})
        self.enrolled = True
        return httpx.Response(200, json={"reauth_token": "with a code"} if path == "/api/v1/auth/reauth" else tokens)

    async def edge(self, method, path, **request):
        return self._edge_sync(method, path, **request)


@pytest.fixture
def clock(monkeypatch):
    """The harness's clock, which its sleep moves; the stack reads the same one."""
    now = SimpleNamespace(at=1_800_000_000.0, slept=[])

    def sleep(seconds):
        now.slept.append(seconds)
        now.at += seconds

    monkeypatch.setattr(e2e.time, "time", lambda: now.at)
    monkeypatch.setattr(e2e.time, "sleep", sleep)
    return now


def _provision(stack, monkeypatch, **more):
    printed = f"user_id={CHAT_USER.id}\nset_password_url=http://app.e2e.invalid/x?token=t\n"
    monkeypatch.setattr(e2e, "_compose", lambda *_, **__: SimpleNamespace(returncode=0, stderr="", stdout=printed))
    return e2e.provision_clinician(stack, "clin-x@test.invalid", "+15555550100", **more)


async def test_mvp_344_a_clinician_enrolls_at_the_first_login_and_signs_in_again_with_a_code(monkeypatch, clock):
    stack = _MfaStack()
    clinician = _provision(stack, monkeypatch)
    assert clinician.access_token == TOKENS["access_token"] and clinician.role == "clinician"
    assert stack.sent == [("users/account-setup", None, None), ("auth/login", None, None),
                          ("auth/mfa/enroll/start", "e", None), ("auth/mfa/enroll/confirm", "e", None)]
    stack.sent.clear()
    for _ in range(3):  # each needs a code of its own, within the same 30 seconds
        assert await e2e.sign_in(stack, clinician) == TOKENS
    assert [path for path, *_ in stack.sent] == ["auth/login", "auth/mfa/verify"] * 3
    assert await e2e.reauth(stack, clinician) == "with a code"


async def test_mvp_344_a_sign_in_waits_for_a_code_that_was_not_used(monkeypatch, clock):
    """Each code works once, and one of the next 30 seconds works already: the second sign-in does not wait."""
    clinician = _provision(_MfaStack(), monkeypatch)
    assert clock.slept == []
    app = clinician.authenticator
    codes = [app.code() for _ in range(2)]
    assert len(set(codes)) == 2 and len(clock.slept) == 1 and 0 < clock.slept[0] <= 30.5
    assert TOTP_SECRET not in repr(clinician) and not any(code in repr(codes) for code in map(str, codes))


async def test_mvp_344_a_patient_can_get_a_second_factor_too(clock):
    stack = _MfaStack()
    user = await e2e.enroll_second_factor(stack, CHAT_USER)
    assert stack.sent == [("auth/reauth", CHAT_USER.access_token, None),
                          ("auth/mfa/enroll/start", CHAT_USER.access_token, {"X-Reauth-Token": "for sensitive"}),
                          ("auth/mfa/enroll/confirm", CHAT_USER.access_token, None)]
    assert (user.id, user.access_token) == (CHAT_USER.id, CHAT_USER.access_token) and CHAT_USER.authenticator is None
    assert await e2e.reauth(stack, user) == "with a code"


async def test_mvp_344_the_harness_fails_when_no_second_factor_is_asked_for(monkeypatch, clock):
    with pytest.raises(AssertionError, match="not asked to set up a second factor"):
        _provision(_MfaStack(asks=False), monkeypatch)
    stack = _MfaStack()
    clinician = _provision(stack, monkeypatch)
    stack.asks = False
    with pytest.raises(AssertionError, match="not asked for the second factor"):
        await e2e.sign_in(stack, clinician)
    with pytest.raises(AssertionError, match="asks for a second factor"):
        await e2e.sign_in(_MfaStack(enrolled=True), CHAT_USER)


async def test_mvp_344_a_limited_second_factor_is_waited_out(monkeypatch, clock):
    """All clients of a stack share one bucket of 10 a minute."""
    assert _provision(_MfaStack(limited=2), monkeypatch).access_token == TOKENS["access_token"]
    assert clock.slept == [7.0, 7.0]


@pytest.mark.parametrize("offset", [0, 29])
async def test_mvp_344_after_a_long_wait_the_harness_gives_a_code_of_then(monkeypatch, clock, offset):
    """The body of before the 429 holds a code whose time is over when Retry-After has passed."""
    clock.at += offset
    enrolling = [MFA + "enroll/start", MFA + "enroll/confirm"]
    stack = _MfaStack(retry_after=60, full=enrolling)
    clinician = _provision(stack, monkeypatch)
    stack.full = [MFA + "verify"]
    assert await e2e.sign_in(stack, clinician) == TOKENS
    stack.full = ["/api/v1/auth/reauth"]
    assert await e2e.reauth(stack, clinician) == "with a code"
    patients = _MfaStack(retry_after=60, full=["/api/v1/auth/reauth", *enrolling])
    user = await e2e.enroll_second_factor(patients, CHAT_USER)
    assert user.authenticator is not None and patients.enrolled and not patients.full
    assert clock.slept.count(60.0) == 7


async def test_mvp_344_a_limit_that_does_not_end_fails_the_step(clock):
    stack = _MfaStack(limited=9)
    with pytest.raises(AssertionError, match="enroll start: HTTP 429"):
        await e2e.enroll_second_factor(stack, CHAT_USER)
    assert clock.slept == [7.0] * (e2e.LOGIN_ATTEMPTS - 1)
