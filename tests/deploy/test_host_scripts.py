"""WS-05.F5: the scripts of the AWS host. ``solace-host.sh`` does DEPLOY.md 6.2 to 6.6 and the drill from the bucket;
``heartbeat.py`` tells the watcher outside the host whether alerts, mails and the edge work.

The scripts run as they are, on a folder that stands for the root of the host, with recorders in place of docker, aws and
the commands of the system. The drill also runs against a real Postgres, and everything once in Amazon Linux 2023."""
import ast
import base64
import contextlib
import datetime
import http.server
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from pathlib import Path

import pytest
from botocore.loaders import Loader
from botocore.model import ServiceModel
from botocore.validate import ParamValidator

from deploy.env.registry import APP_SERVICES
from scripts.db.gen_certs import main as gen_certs
from tests.deploy.conftest import PROFILES, REPO, ComposeProject, _scrubbed_env, strict_env_file
from tests.deploy.test_mvp_352_deploy_runbook import (  # noqa: F401 - the fixture terminal
    ASKS_FOR_THE_KEY,
    BACKUP_RUNBOOK,
    DEPLOY,
    KEY,
    STRICT_FILES,
    _section,
    needs_terminal,
    terminal,
)

HOST = REPO / "deploy/host"
SCRIPT = HOST / "solace-host.sh"
HEARTBEAT = HOST / "heartbeat.py"
ALERTING = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
#: the official image of Docker Hub
AMAZON_LINUX = "amazonlinux:2023@sha256:e07470f44106801bb05869f234fb902712e1aaf5dc6c55d57bfe0c098caab92c"
STACK_FILES = STRICT_FILES.split(":")

# One recorder under every name. It writes down what it was called with, and answers with the first rule whose pattern is in
# the call: [pattern, output, exit code, seconds]. A list of outputs is used up one by one; the last one stays.
RECORDER = r'''#!/usr/bin/env python3
import json, os, re, signal, sys, time
here = os.path.dirname(os.path.realpath(__file__))
call = " ".join([os.path.basename(sys.argv[0])] + sys.argv[1:])
seen = {name: os.environ.get(name) for name in ("BACKUP_TARGET_DIR", "SOLACE_IMAGE_TAG", "COMPOSE_PROJECT_NAME", "COMPOSE_ENV_FILES",
                                                "COMPOSE_FILE", "PGOPTIONS")}
if call.startswith("docker"):
    signal.signal(signal.SIGINT, signal.SIG_DFL)    # like the real client, which ends on Ctrl-C also below a shell that ignores it
key = os.path.join(json.load(open(here + "/root.json")), "run/solace-age/key.txt")
seen["key"] = oct(os.stat(key).st_mode & 0o777) if os.path.isfile(key) else None
with open(here + "/calls", "a") as calls:
    calls.write(json.dumps([call, seen]) + "\n")
for number, (pattern, output, code, seconds) in enumerate(json.load(open(here + "/answers.json"))):
    if re.search(pattern, call):
        if isinstance(output, list):
            used = here + "/used%d" % number
            at = os.path.getsize(used) if os.path.exists(used) else 0
            open(used, "a").write("x")
            output = output[min(at, len(output) - 1)]
        time.sleep(seconds)
        sys.stdout.write(output)
        sys.exit(code)
'''
FAKES = ("docker", "aws", "systemctl", "mountpoint", "id", "sleep", "df", "fallocate")
PLENTY = "Filesystem 1024-blocks Used Available Capacity Mounted\n/dev/x 99999999 1 99999998 1% /\n"
#: every service of the stack as `docker inspect` shows a good start; `docker compose ps` can call a dead one healthy (WS-03.F11)
SERVICES = ("postgres", "migrate", "redis", "kafka", "pg-backup", "alertmanager", "prometheus", "caddy", *APP_SERVICES)
NO_HEALTHCHECK = {"prometheus", "caddy"}
PLACES = re.compile(r"(?<![\w$}])/(?:opt|etc|run|mnt|proc|var/lib/docker|var/lib/solace-heartbeat|var/tmp)\b")


def _ps(**states):
    states = dict.fromkeys(SERVICES, "running|healthy|0") | dict.fromkeys(NO_HEALTHCHECK, "running||0") | {
        "migrate": "exited||0"} | {name.replace("_", "-"): state for name, state in states.items()}
    return "".join(f"{name}|{state}\n" for name, state in states.items())


class Host:
    """A folder that stands for the root of the host, and the scripts with their places moved into it."""

    def __init__(self, base: Path, *, environment="staging"):
        self.base, self.root, self.bin = base, base / "root", base / "bin"
        self.bin.mkdir(parents=True)
        shutil.copytree(HOST, self.root / "opt/solace/deploy/host") if HOST.is_dir() else None
        self.script = self.root / "opt/solace/deploy/host/solace-host.sh"
        self.heartbeat = self.root / "opt/solace/deploy/host/heartbeat.py"
        for file in (self.script, self.heartbeat):
            file.write_text(self.moved(file.read_text(encoding="utf-8")).replace('"$tries" -lt 90', '"$tries" -lt 4'), encoding="utf-8")
        self.put("opt/solace-staging-ready")
        self.put(f"opt/solace/deploy/secrets/{environment}.sops.yaml", "synthetic: true\n")
        self.put(f"etc/solace/{environment}.env", f"ENVIRONMENT={environment}\n")
        self.put("etc/systemd/system/solace-audit-verify.service",
                 f"[Service]\nEnvironment=COMPOSE_ENV_FILES=/etc/solace/{environment}.env\n".replace("/etc", f"{self.root}/etc"))
        self.put("proc/meminfo", "MemTotal: 16000000 kB\nMemAvailable: 8000000 kB\n")
        for place in ("run/secrets", "mnt", "var/tmp", "var/lib/docker", "var/lib/solace-heartbeat"):
            (self.root / place).mkdir(parents=True)
        self.put("var/lib/docker/solace-reserve", "synthetic")
        self.environment = environment
        (self.bin / "recorder").write_text(RECORDER, encoding="utf-8")
        (self.bin / "recorder").chmod(0o755)
        (self.bin / "root.json").write_text(json.dumps(str(self.root)), encoding="utf-8")
        for name in FAKES:
            (self.bin / name).symlink_to("recorder")
        self.settings = {"ENVIRONMENT": environment}
        self.settings["BACKUP_TARGET_DIR"] = f"{self.root}/mnt/solace-backup/postgres"
        self.rules = []

    def moved(self, text):
        return PLACES.sub(lambda m: f"{self.root}{m[0]}", text)

    def put(self, name, text=""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def rendered(self):
        for name in ("key-ids.json", "server.key"):
            self.put(f"run/secrets/{self.environment}/{name}", "synthetic")
        return self

    def answer(self, pattern, output="", code=0, seconds=0):
        """The rules that a test adds come before the usual ones."""
        self.rules.append([pattern, output, code, seconds])
        return self

    def env(self, **more):
        usual = [
            [r"^id -u", "0\n", 0, 0], [r"^df ", PLENTY, 0, 0],
            [r"^docker compose config --environment", "".join(f"{k}={v}\n" for k, v in self.settings.items()), 0, 0],
            [r"^docker compose config --services", "".join(f"{s}\n" for s in SERVICES), 0, 0],
            [r"^docker compose ps -a -q ", "", 0, 0], [r"^docker compose ps -a -q$", "synthetic\n", 0, 0],
            [r"^docker inspect --format", _ps(), 0, 0],
            [r"to_regclass", "event_outbox\n", 0, 0],
            [r"user-service stat -c %Y", f"{int(time.time()) + 100}\n", 0, 0],
            [r"backup status", "backup_target=s3\n", 0, 0]]
        (self.bin / "answers.json").write_text(json.dumps(self.rules + usual), encoding="utf-8")
        return _scrubbed_env() | {"PATH": f"{self.bin}:{os.environ['PATH']}", "HOME": str(self.base)} | more

    def run(self, *args, timeout=60, **more):
        return subprocess.run(["bash", str(self.script), *args], env=self.env(**more), cwd=self.base, stdin=subprocess.DEVNULL,  # noqa: S603, S607
                              capture_output=True, text=True, timeout=timeout, check=False)

    def start(self, *args):
        # pytest may run under nohup, and bash cannot trap a signal that it was told to ignore
        return subprocess.Popen(["env", "--default-signal=HUP", "bash", str(self.script), *args], env=self.env(), cwd=self.base,  # noqa: S603, S607
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)

    def seen(self):
        """[call, what it saw], with the places of the real host."""
        calls = self.bin / "calls"
        return [json.loads(line.replace(str(self.root), "")) for line in calls.read_text().splitlines()] if calls.exists() else []

    def calls(self, *starts):
        return [call for call, _ in self.seen() if not starts or call.startswith(starts)]


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path / "host")


def _in_order(calls, *wanted):
    """Each text is in a call, one after the other."""
    left = iter(calls)
    missing = [text for text in wanted if not any(text in call for call in left)]
    assert missing == [], calls


# --- the documents and the script say the same --------------------------------------------------------------------


def _part(number):
    return re.split(r"\n### ", _section(DEPLOY, "6.").split(f"\n### {number} ", 1)[1], maxsplit=1)[0]


def _blocks(text):
    return [textwrap.dedent(b) for b in re.findall(r"^ *```bash\n(.*?)^ *```$", text, re.M | re.S)]


def _marked(section):
    """What stands in the script between ``# >>> DEPLOY.md 6.2`` and ``# <<<``, with the name of the environment put in."""
    found, = re.findall(rf"^ *# >>> DEPLOY\.md {re.escape(section)}\n(.*?)^ *# <<<$", SCRIPT.read_text(encoding="utf-8"), re.M | re.S)
    return textwrap.dedent(found).replace("'\"$NAME\"'", "staging")


def test_the_key_and_the_render_are_the_blocks_of_the_guide():
    key, = (b for b in _blocks(_part("6.2")) if "stty -echo" in b)
    render, = (b for b in _blocks(_part("6.3")) if "deploy.render_secrets" in b)
    destroy, = (b for b in _blocks(_part("6.3")) if "shred" in b)
    assert _marked("6.2") == key
    assert _marked("6.3") == render
    assert _marked("6.3, the end") == destroy


def test_the_first_start_gives_the_commands_of_the_guide(host):
    documented = [line for b in _blocks(_part("6.4") + _part("6.5")) for line in b.splitlines() if line.startswith(("docker ", "install "))]
    assert len(documented) >= 6
    target = documented.pop(0)
    assert target == "install -d -m 0700 /mnt/solace-backup/postgres" and target in SCRIPT.read_text(encoding="utf-8")
    assert host.rendered().run("first-start").returncode == 0
    given = [re.sub(r" -(?:X|A|t|v ON_ERROR_STOP=1)(?= )", "", call) for call in host.calls("docker")]
    _in_order(given, *(" ".join(shlex.split(line)) for line in documented[:-1]))
    compose = {(seen["COMPOSE_ENV_FILES"], seen["COMPOSE_FILE"], seen["COMPOSE_PROJECT_NAME"])
               for call, seen in host.seen() if call.startswith("docker compose")}
    assert compose == {("/etc/solace/staging.env", STRICT_FILES, "solace")}


def test_the_guide_and_the_runbook_name_only_commands_that_exist(host):
    named = set(re.findall(r"solace-host\.sh ([a-z-]+)", DEPLOY + BACKUP_RUNBOOK + ALERTING))
    usage = host.run()
    assert usage.returncode == 64 and named == set(re.search(r"usage: \S+ ([a-z|-]+)", usage.stderr)[1].split("|"))
    assert named == {"unlock", "first-start", "check", "drill"} and host.run("other").returncode == 64
    assert host.run("check", "more").returncode == 64 and host.calls() == []


# --- before anything ----------------------------------------------------------------------------------------------

COMMANDS = ("unlock", "first-start", "check", "drill")


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("trouble,said", [
    ("not-root", "as root"), ("not-ready", "solace-staging-ready"), ("no-volume", "/var/lib/docker"),
    ("no-settings", "exactly one settings file"), ("two-settings", "exactly one settings file"),
    ("another-host", "made for another environment")])
def test_a_host_that_is_not_as_it_should_be_is_left_alone(host, command, trouble, said):
    host.rendered()
    if trouble == "not-root":
        host.answer("^id -u", "1000\n")
    elif trouble == "not-ready":
        (host.root / "opt/solace-staging-ready").unlink()
    elif trouble == "no-volume":
        host.answer("^mountpoint .*var/lib/docker", code=1)
    elif trouble == "no-settings":
        (host.root / "etc/solace/staging.env").unlink()
    elif trouble == "two-settings":
        host.put("etc/solace/production.env")
    else:                                            # DEPLOY.md 2.1: the nightly check reads the file that UserData wrote down
        host.put("etc/systemd/system/solace-audit-verify.service", "Environment=COMPOSE_ENV_FILES=/etc/solace/production.env\n")
    done = host.run(command)
    assert done.returncode != 0 and said in done.stderr, done.stderr
    assert host.calls("docker", "aws", "systemctl") == []


# --- unlock -------------------------------------------------------------------------------------------------------


def _unlock(host, terminal, *, paste=f"{KEY}\n\x04"):  # noqa: F811
    env = host.env()
    terminal.type(f"export PATH={shlex.quote(env['PATH'])}\nbash {host.script} unlock; echo \"left with $((100 + $?))\"\n")
    asked = terminal.read_until(ASKS_FOR_THE_KEY, timeout=15)
    if asked and paste:
        terminal.type(paste)
        time.sleep(0.3)
    return asked


def _left(terminal):  # noqa: F811
    assert terminal.read_until(r"left with 1\d\d", timeout=20), terminal.shown[-2000:]
    return int(re.findall(r"left with 1(\d\d)", terminal.shown)[-1])


def _key_is_gone(host):
    return not (host.root / "run/solace-age").exists()


@needs_terminal
@pytest.mark.parametrize("environment", ["staging", "production"])
def test_unlock_renders_with_the_pasted_key_and_destroys_it(tmp_path, terminal, environment):  # noqa: F811
    host = Host(tmp_path / "host", environment=environment)
    host.rendered()                                  # what the render would make; the recorder makes nothing
    assert _unlock(host, terminal)
    assert _left(terminal) == 0, terminal.shown
    assert KEY not in terminal.shown and "The key is in place" in terminal.shown and _key_is_gone(host)
    build, scan, render = (seen for seen in host.seen() if seen[0].startswith("docker"))
    assert build[0] == "docker build -f deploy/sops/Dockerfile -t solace/sops-tools ."
    assert f"-m deploy.env.scan_env_file /etc/solace/{environment}.env" in scan[0]
    # the settings are checked, and the image is there, before anybody pastes a key
    assert (build[1]["key"], scan[1]["key"], render[1]["key"]) == (None, None, "0o400")
    assert f"deploy.render_secrets --env {environment} --sops-file deploy/secrets/{environment}.sops.yaml --out /run/secrets/{environment}" in render[0]
    assert KEY not in json.dumps(host.seen())        # in no argument


@needs_terminal
def test_unlock_destroys_the_key_when_the_render_fails(host, terminal):  # noqa: F811
    host.answer("render_secrets", code=1)
    assert _unlock(host, terminal) and _left(terminal) != 0
    assert _key_is_gone(host) and "the secrets were not rendered" in terminal.shown


@needs_terminal
@pytest.mark.parametrize("moment", ["while it waits for the key", "while it renders"])
def test_unlock_destroys_the_key_when_it_is_broken_off(host, terminal, moment):  # noqa: F811
    host.put("run/solace-age/key.txt", "an older key")
    host.answer("render_secrets", seconds=20)
    waits = moment == "while it waits for the key"
    assert _unlock(host, terminal, paste=None if waits else f"{KEY}\n\x04")
    if not waits:
        end = time.monotonic() + 10
        while not any("render_secrets" in call for call in host.calls()):
            assert time.monotonic() < end
            time.sleep(0.1)
    terminal.type("\x03")
    terminal.type("echo \"left with $((100 + 1))\"\n")
    _left(terminal)
    assert _key_is_gone(host)
    terminal.type("echo visible-$((40 + 2))\n")
    assert terminal.read_until("visible-42") and "echo visible-$((40 + 2))" in terminal.shown, "the terminal stays blind"


@needs_terminal
def test_unlock_destroys_the_key_when_nobody_reads_its_output_any_more(host, terminal):  # noqa: F811
    """`unlock 2>&1 | tee log`, and tee is gone: the message about the failed render must not end the script before the clean-up."""
    host.answer("render_secrets", code=1, seconds=1)
    env = host.env()
    terminal.type(f"export PATH={shlex.quote(env['PATH'])}\nbash {host.script} unlock 2>&1 | sed -u '/in place/q'; "
                  f"echo \"left with $((100 + PIPESTATUS[0]))\"\n")
    assert terminal.read_until(ASKS_FOR_THE_KEY, timeout=15)
    terminal.type(f"{KEY}\n\x04")
    assert _left(terminal) == 1, terminal.shown
    assert "The key is in place" in terminal.shown and _key_is_gone(host)


def test_a_second_ctrl_c_does_not_save_the_key(host):
    key = host.put("run/solace-age/key.txt", "an older key")
    host.answer("^docker build", "").put("begun", "")
    (host.bin / "shred").write_text(f"""#!/bin/sh
echo >>"{host.root}/begun"
/bin/sleep 2
exec {shutil.which("shred")} "$@"
""", encoding="utf-8")
    (host.bin / "shred").chmod(0o755)
    running = host.start("unlock")
    for times in (1, 2):
        _wait(lambda n=times: (host.root / "begun").read_text().count("\n") >= n or running.poll() is not None)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(running.pid, signal.SIGINT)
    running.communicate(timeout=30)
    assert running.returncode != 0 and not key.exists() and _key_is_gone(host)


@needs_terminal
def test_an_empty_paste_renders_nothing(host, terminal):  # noqa: F811
    host.put("run/solace-age/key.txt", "an older key")
    assert _unlock(host, terminal, paste="\x04") and _left(terminal) != 0
    assert not any("render_secrets" in call for call in host.calls()) and _key_is_gone(host)


@needs_terminal
@pytest.mark.parametrize("trouble,said", [
    ("tmpfs", "/run/secrets"), ("sops-file", "staging.sops.yaml"), ("image", "tools"), ("scan", "settings")])
def test_unlock_asks_for_no_key_that_it_cannot_use(host, terminal, trouble, said):  # noqa: F811
    if trouble == "tmpfs":
        host.answer("^mountpoint .*run/secrets", code=1)
    elif trouble == "sops-file":
        (host.root / "opt/solace/deploy/secrets/staging.sops.yaml").unlink()
    else:
        host.answer("^docker build" if trouble == "image" else "scan_env_file", code=1)
    env = host.env()
    terminal.type(f"export PATH={shlex.quote(env['PATH'])}\nbash {host.script} unlock; echo \"left with $((100 + $?))\"\n")
    assert _left(terminal) != 0
    assert "Paste the key" not in terminal.shown and said in terminal.shown.split("STOP", 1)[1]


def test_unlock_without_a_terminal_reads_no_key(host):
    done = host.run("unlock")                        # through `ssm send-command` the key would stay in the history of AWS
    assert done.returncode != 0 and "render_secrets" not in " ".join(host.calls())


# --- first-start --------------------------------------------------------------------------------------------------

WAITING = "safety-service|crisis.detected|PENDING|2|2026-12-01 10:00:00+00|2026-12-01 11:00:00+00\n"
EVENTS = r"FROM event_outbox WHERE"


START = "docker compose up -d --force-recreate --no-build"      # built just before: the start asks no registry (WS-04.F6)


def test_a_first_start_ends_with_the_audit_check_and_the_heartbeat(host):
    done = host.rendered().run("first-start")
    assert done.returncode == 0, done.stderr
    _in_order(host.calls(), "docker compose ps -a -q", "docker compose up -d --wait postgres", "to_regclass", EVENTS, "docker compose build",
              "systemctl daemon-reload", "systemctl enable --now solace-heartbeat.timer", "docker compose ps -a -q",
              START, "docker inspect --format", "systemctl start solace-audit-verify",
              "user-service stat -c %Y /textfile/solace_audit.prom")
    for unit in ("solace-heartbeat.service", "solace-heartbeat.timer"):
        installed = host.root / "etc/systemd/system" / unit
        assert installed.read_text(encoding="utf-8") == (HOST / unit).read_text(encoding="utf-8")
        assert stat.S_IMODE(installed.stat().st_mode) == 0o644
    target = host.root / "mnt/solace-backup/postgres"
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


@pytest.mark.parametrize("answer", ["0123456789ab\n", None], ids=["runs", "nobody-knows"])
def test_a_first_start_never_touches_a_stack_that_runs(host, answer):
    """`up --force-recreate` stops the database first: a crisis that a service finds in that moment is lost."""
    host.answer("^docker compose ps -a -q", answer or "", 0 if answer else 1)
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and not any(" up " in c or " build" in c for c in host.calls("docker"))
    if answer:
        assert "Stop the services in order" in done.stderr and "docs/runbooks/deploy.md" in done.stderr
    asked, = host.calls("docker compose ps -a -q")
    assert set(APP_SERVICES) | {"caddy"} <= set(asked.split()) and "postgres" not in asked.split()     # it may run already
    for state in ("running", "restarting", "paused"):
        assert f"--status {state}" in asked


def _docker_dies_in_the_build(host):
    (host.bin / "docker").unlink()
    (host.bin / "docker").write_text(f"""#!/bin/sh
case "$*" in "compose build") touch "{host.bin}/built" ;; "compose ps -a -q"*) [ ! -e "{host.bin}/built" ] || exit 1 ;; esac
exec "{host.bin}/recorded/docker" "$@"
""", encoding="utf-8")
    (host.bin / "docker").chmod(0o755)
    (host.bin / "recorded").mkdir()
    (host.bin / "recorded/docker").symlink_to("../recorder")
    (host.bin / "recorded/answers.json").symlink_to("../answers.json")


@pytest.mark.parametrize("answer", ["0123456789ab\n", None], ids=["runs", "nobody-knows"])
def test_a_first_start_asks_again_after_the_build(host, answer):
    """The build takes many minutes. Somebody else can start the stack in that time, by hand or from a second session."""
    if answer:
        host.answer("^docker compose ps -a -q", ["", answer])
    else:
        _docker_dies_in_the_build(host)
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and "docker compose build" in host.calls()
    assert START not in host.calls() and host.calls("systemctl start") == []
    assert ("Stop the services in order" if answer else "nobody knows whether the stack runs") in done.stderr


def test_a_first_start_whose_build_fails_says_that_the_images_can_be_here_already(host):
    """WS-04.F6: after a reboot they are, and a registry that does not answer must not keep the crisis path down."""
    host.answer("^docker compose build", "", 1)
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and not any(" up " in c and "postgres" not in c for c in host.calls("docker"))
    assert "with the tag" in done.stderr and "DEPLOY.md 6.5, without the build" in done.stderr


def test_a_second_first_start_beside_the_first_touches_nothing(host):
    """The window of the first one froze, and the script in it goes on."""
    host.answer("^docker compose build", seconds=3)
    first = host.rendered().start("first-start")
    _wait(lambda: "docker compose build" in host.calls())
    before = len(host.calls("docker", "systemctl"))
    second = host.run("first-start")
    assert second.returncode != 0 and "another first-start" in second.stderr
    assert len(host.calls("docker", "systemctl")) == before and first.poll() is None
    _, err = first.communicate(timeout=30)
    assert first.returncode == 0 and host.calls().count(START) == 1, err


STARTING = _ps(user_service="running|starting|0")
NO_HEARTBEAT = "the heartbeat does not run"


@pytest.mark.parametrize("how", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
@pytest.mark.parametrize("moment,step,said", [
    ("the build", "docker compose build", "started at most Postgres"), ("the wait", "sleep", "go on without this script")])
def test_a_first_start_that_is_broken_off_says_what_runs(host, how, moment, step, said):
    host.answer(f"^{step}", seconds=2).answer("^docker inspect --format", STARTING)
    running = host.rendered().start("first-start")
    _wait(lambda: host.calls(step))
    os.killpg(running.pid, how)
    _, err = running.communicate(timeout=30)
    assert running.returncode == 1 and "broken off" in err and said in err.split("broken off", 1)[1], err
    # the stack goes on, so somebody outside has to watch it already
    begun = START in host.calls()
    assert begun == (moment == "the wait") and begun == ("systemctl enable --now solace-heartbeat.timer" in host.calls())
    if begun:
        assert "solace-audit-verify" in err and "run check" in err
    assert NO_HEARTBEAT not in err


def test_a_first_start_goes_on_when_nobody_reads_its_output_any_more(host):
    host.answer("^sleep", seconds=1).answer("^docker inspect --format", [STARTING, STARTING, _ps()])
    running = host.rendered().start("first-start")
    _wait(lambda: host.calls("sleep"))
    running.stdout.close()
    running.stderr.close()
    assert running.wait(timeout=30) == 0 and "systemctl start solace-audit-verify" in host.calls()


def test_a_first_start_of_a_running_stack_gives_it_the_heartbeat_all_the_same(host):
    """Somebody started it by hand. Nobody has to take a crisis service down for a timer."""
    host.answer("^docker compose ps -a -q", "0123456789ab\n")
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and "systemctl enable --now solace-heartbeat.timer" in host.calls() and "heartbeat" in done.stderr
    assert (host.root / "etc/systemd/system/solace-heartbeat.timer").is_file() and host.calls("docker compose up") == []


def test_a_heartbeat_that_cannot_be_installed_does_not_keep_the_stack_down(host):
    host.answer("systemctl enable --now solace-heartbeat.timer", code=1)
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and "heartbeat does not" in done.stderr and START in host.calls()


@pytest.mark.parametrize("end", ["broken off in the wait", "broken off in the audit check", "a service does not work", "docker is gone",
                                 "the audit check failed", "somebody else started it"])
def test_no_end_of_a_first_start_keeps_a_missing_heartbeat_to_itself(host, end):
    """The stack goes on without this script, and nobody outside would hear when its alerts die."""
    host.answer("systemctl enable --now solace-heartbeat.timer", code=1)
    step = {"broken off in the wait": "sleep", "broken off in the audit check": "systemctl start solace-audit-verify"}.get(end)
    if step:
        host.answer(f"^{step}", seconds=2)
    if end in ("broken off in the wait", "a service does not work"):
        host.answer("^docker inspect --format", STARTING)
    elif end == "docker is gone":
        _docker_dies_in_the_build(host)
    elif end == "the audit check failed":
        host.answer("systemctl start solace-audit-verify", code=1)
    elif end == "somebody else started it":
        host.answer("^docker compose ps -a -q", ["", "0123456789ab\n"])
    running = host.rendered().start("first-start")
    if step:
        _wait(lambda: host.calls(step))
        os.killpg(running.pid, signal.SIGINT)
    _, err = running.communicate(timeout=30)
    assert running.returncode == 1 and err.count(NO_HEARTBEAT) == 1 and "repeat this command" in err.split(NO_HEARTBEAT)[1], err
    assert "only the audit check is missing" not in err and "Its heartbeat is installed" not in err
    assert end != "the audit check failed" or "journalctl -u solace-audit-verify" in err


def test_a_heartbeat_that_the_second_try_installs_is_not_missing(host):
    """Somebody else started the stack during the build, so first-start tries once more."""
    host.answer("^docker compose ps -a -q", ["", "0123456789ab\n"])
    (host.bin / "systemctl").unlink()
    (host.bin / "systemctl").write_text(f"""#!/bin/sh
[ "$1" != enable ] || [ -e "{host.bin}/tried" ] || {{ touch "{host.bin}/tried"; exit 1; }}
""", encoding="utf-8")
    (host.bin / "systemctl").chmod(0o755)
    done = host.rendered().run("first-start")
    assert done.returncode == 1 and "Its heartbeat is installed" in done.stderr and NO_HEARTBEAT not in done.stderr


def test_a_first_start_stops_when_crisis_events_wait(host):
    host.answer(EVENTS, WAITING)
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and WAITING.strip() in done.stdout + done.stderr and "clinical lead" in done.stderr
    assert host.calls("docker compose up") == ["docker compose up -d --wait postgres"] and host.calls("docker compose build", "systemctl") == []
    # when they have decided that these may page, the same command goes on, and still shows them
    (host.bin / "calls").unlink()
    done = host.run("first-start", "--events-decided")
    assert done.returncode == 0 and WAITING.strip() in done.stdout + done.stderr


@pytest.mark.parametrize("fails", ["to_regclass", EVENTS, "up -d --wait postgres"])
def test_a_first_start_stops_when_nobody_knows_whether_events_wait(host, fails):
    host.answer(fails, code=1)
    assert host.rendered().run("first-start").returncode != 0 and host.calls("docker compose build", "systemctl") == []


def test_an_empty_database_has_no_events(host):
    host.answer("to_regclass", "\n")
    assert host.rendered().run("first-start").returncode == 0 and START in host.calls()
    assert not any(EVENTS in call for call in host.calls())


@pytest.mark.parametrize("state,said", [
    ({"safety_service": "running|unhealthy|0"}, "safety-service"), ({"migrate": "exited||1"}, "migrate"),
    ({"pg_backup": "restarting||1"}, "pg-backup"), ({"kafka": "exited||0"}, "kafka")])
def test_a_first_start_fails_when_a_service_does_not_become_ready(host, state, said):
    host.answer("^docker inspect --format", _ps(**state))
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and said in done.stderr and host.calls("systemctl start") == []


def test_a_first_start_misses_a_service_without_a_container(host):
    host.answer("^docker inspect --format", _ps().replace("safety-service|running|healthy|0\n", ""))
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and "safety-service" in done.stderr


def test_a_first_start_waits_for_the_services(host):
    host.answer("^docker inspect --format", [_ps(user_service="running|starting|0")] * 3 + [_ps()])
    assert host.rendered().run("first-start").returncode == 0 and len(host.calls("sleep")) == 3


@pytest.mark.parametrize("trouble", ["chain", "old-file"])
def test_a_failed_audit_check_is_an_error_and_the_heartbeat_runs_all_the_same(host, trouble):
    host.answer("systemctl start solace-audit-verify", code=1) if trouble == "chain" else host.answer("user-service stat", "1000\n")
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and "solace-audit-verify" in done.stderr
    assert "systemctl enable --now solace-heartbeat.timer" in host.calls()


def test_a_backup_volume_that_is_not_mounted_is_not_replaced_by_a_directory(host):
    host.settings["BACKUP_TARGET_DIR"] = f"{host.root}/mnt/external/postgres"
    done = host.rendered().run("first-start")
    assert done.returncode != 0 and "BACKUP_TARGET_DIR" in done.stderr
    assert not (host.root / "mnt/external").exists() and host.calls("docker compose up") == []


@pytest.mark.parametrize("trouble,said", [("no-secrets", "unlock"), ("other-settings", "ENVIRONMENT")])
def test_a_first_start_needs_the_secrets_and_the_settings_of_this_environment(host, trouble, said):
    if trouble == "other-settings":
        host.rendered().settings["ENVIRONMENT"] = "production"
    done = host.run("first-start")
    assert done.returncode != 0 and said in done.stderr and host.calls("docker compose up") == []


# --- check --------------------------------------------------------------------------------------------------------


def _whole(host):
    host.heartbeat.write_text("print('AlertPathOk=1')\n", encoding="utf-8")
    return host.rendered().answer("user-service stat", f"{int(time.time()) - 3600}\n")


def test_check_says_that_everything_works_and_changes_nothing(host):
    done = _whole(host).run("check")
    assert done.returncode == 0 and "NOT OK" not in done.stdout and done.stdout.count("ok ") >= 5, done.stdout + done.stderr
    assert not any(re.search(r" (up|stop|restart|down|rm|build|start|enable) ", f"{c} ") for c in host.calls("docker", "systemctl"))
    assert "solace-staging-watch" in done.stdout                   # what it cannot see


@pytest.mark.parametrize("pattern,output,code,said", [
    ("^docker inspect --format", _ps(orchestrator_service="running|unhealthy|0"), 0, "orchestrator-service"),
    ("backup status", "backup_target=s3\nnot backed up: too old\n", 1, "not backed up"),
    ("backup status", "backup_target=local\n", 0, "backup_target=local"),
    ("user-service stat", "1000\n", 0, "audit"), ("user-service stat", "", 1, "audit"),
    ("is-active .*solace-heartbeat.timer", "", 3, "heartbeat"), ("is-active .*solace-audit-verify.timer", "", 3, "audit")])
def test_check_names_what_is_broken(host, pattern, output, code, said):
    done = _whole(host.answer(pattern, output, code)).run("check")
    assert done.returncode == 1 and said in done.stdout.split("NOT OK", 1)[1], done.stdout


def test_check_shows_a_bad_heartbeat_and_a_key_that_was_left(host):
    _whole(host).heartbeat.write_text("import sys\nassert sys.argv[1:] == ['--dry-run']\nprint('EdgeOk=0: HTTPError')\nsys.exit(1)\n")
    host.put("run/solace-age/key.txt", "synthetic")
    done = host.run("check")
    assert done.returncode == 1 and "EdgeOk=0" in done.stdout and "age key" in done.stdout.split("NOT OK", 1)[1]


# --- drill --------------------------------------------------------------------------------------------------------

URI = "s3://solace-staging-backupbucket-check/postgres"
MADE = "20261227T100000Z"
MANIFEST = f'{{\n  "backup_id": "{MADE}",\n  "start_wal_segment": "000000010000000000000003",\n}}\n'
CHANGED = int(datetime.datetime(2026, 12, 27, 11, 0, tzinfo=datetime.UTC).timestamp())
COUNTS = "users 3\nconsent_records 6\nmemory_records 9\ncrisis_alerts 1\naudit_events 12\n"


def _drill(host, *, lost=(), recovered="2026-12-27T10:58:00Z"):
    """A host on which every step of the drill works; ``aws s3 sync`` makes the copy."""
    host.settings["BACKUP_S3_URI"] = URI
    (host.bin / "aws").unlink()
    (host.bin / "aws").write_text(f"""#!/bin/sh
"{host.bin}/recorder-aws" "$@" || exit $?
[ "$2" = sync ] || exit 0
mkdir -p "$4/base/{MADE}" "$4/wal"
printf '%s' '{MANIFEST}' >"$4/base/{MADE}/manifest.json"
: >"$4/wal/000000010000000000000003.gpg"
""", encoding="utf-8")
    (host.bin / "aws").chmod(0o755)
    (host.bin / "recorder-aws").symlink_to("recorder")
    host.answer(r"s3 ls .*--summarize", "Total Objects: 5\n   Total Size: 4096\n")
    host.answer(r"du -sk", "50000\t/var/lib/postgresql/data\n")
    host.answer(r"greatest", f"{CHANGED}\n")
    host.answer(r"-p solace-drill run .*pg-restore", f"restore_seconds=7 backup_id={MADE} recovered_to={recovered}\n")
    host.answer(r"-p solace-drill exec .*ORDER BY chain_seq DESC", f"12 {'a' * 64}\n")
    host.answer(r"exec .*event_hash = ", "0\n" if "tip" in lost else "1\n")
    restored = COUNTS.replace("crisis_alerts 1", "crisis_alerts 0") if "row" in lost else COUNTS
    host.answer(r"-p solace-drill exec .*count\(\*\)", restored)
    host.answer(r"exec .*count\(\*\)", COUNTS)
    return host.rendered()


def _report(done):
    return json.loads(done.stdout)


def test_a_drill_reports_the_target_the_loss_and_the_time(host):
    done = _drill(host).run("drill")
    assert done.returncode == 0, done.stderr
    report = _report(done)
    assert report["passed"] is True and report["target"] == "s3" and report["backup_id"] == MADE
    assert report["rpo_seconds"] == 120 and report["last_change"] == "2026-12-27T11:00:00Z" and report["recovered_to"] == "2026-12-27T10:58:00Z"
    assert 0 <= report["rto_seconds"] < 60 and report["restore_seconds"] == 7 and report["audit_tip_matches"] is True
    assert report["counts"]["crisis_alerts"] == {"live": 1, "restored": 1} and len(report["counts"]) == 5
    assert report["left_behind"] == [] and report["failed_step"] is None
    assert list((host.root / "var/tmp").iterdir()) == []


def test_a_drill_only_reads_the_bucket_and_the_running_stack(host):
    """What it changes is in its own project, whose volumes, networks and image have names of their own."""
    assert _drill(host).run("drill").returncode == 0
    listing, sync = host.calls("recorder-aws")
    assert listing.startswith(f"recorder-aws s3 ls {URI}/ ")
    assert re.fullmatch(rf"recorder-aws s3 sync {URI} /var/tmp/solace-drill\.\w+ .*", sync) and "--delete" not in sync
    for call, seen in host.seen():
        if call.startswith("docker compose -p solace-drill "):
            assert "/solace-drill." in seen["BACKUP_TARGET_DIR"] and seen["SOLACE_IMAGE_TAG"] == "solace-drill", call
        elif call.startswith("docker compose "):
            assert re.match(r"docker compose (config --environment$|exec -T (-e PGOPTIONS=-c default_transaction_read_only=on )?postgres (psql|du) )",
                            call), call
            assert "psql" not in call or "default_transaction_read_only=on" in call
        elif call.startswith("docker "):
            assert "solace-drill" in call, call
    assert host.calls("systemctl") == []


@pytest.mark.parametrize("lost,recovered,wrong", [
    (("tip",), "2026-12-27T10:58:00Z", lambda r: r["audit_tip_matches"] is False),
    (("row",), "2026-12-27T10:58:00Z", lambda r: r["counts"]["crisis_alerts"] == {"live": 1, "restored": 0}),
    ((), "2026-12-27T10:44:59Z", lambda r: r["rpo_seconds"] == 901)], ids=["other-audit-row", "row-missing", "too-old"])
def test_a_drill_that_loses_something_fails(host, lost, recovered, wrong):
    done = _drill(host, lost=lost, recovered=recovered).run("drill")
    assert done.returncode == 1 and _report(done)["passed"] is False and wrong(_report(done))


def test_a_drill_that_takes_too_long_fails(host):
    text = host.script.read_text(encoding="utf-8")
    assert text.count("\nRTO_LIMIT=14400\n") == 1             # D-09: 4 hours
    host.script.write_text(text.replace("\nRTO_LIMIT=14400\n", "\nRTO_LIMIT=-1\n"), encoding="utf-8")
    done = _drill(host).run("drill")
    assert done.returncode == 1 and _report(done)["passed"] is False and "longer than 4 hours" in done.stderr


@pytest.mark.parametrize("step,pattern", [
    ("copy", r"s3 sync"), ("restore", r"run .*pg-restore"), ("start", r"-p solace-drill up"), ("compare", r"-p solace-drill exec .*count")])
def test_a_drill_that_fails_cleans_up_and_names_the_step(host, step, pattern):
    host.answer(pattern, code=1)
    done = _drill(host).run("drill")
    report = _report(done)
    assert done.returncode == 1 and report["passed"] is False and report["failed_step"] == step
    assert list((host.root / "var/tmp").iterdir()) == [] and report["left_behind"] == []


@pytest.mark.parametrize("trouble,said", [
    ("local-only", "BACKUP_S3_URI"), ("bucket", "bucket"), ("disk", "room"), ("root-disk", "room"), ("data-disk", "room"), ("memory", "memory"), ("stack", "database"), ("no-rows", "database")])
def test_a_drill_is_refused_before_it_makes_anything(host, trouble, said):
    if trouble == "bucket":
        host.answer("s3 ls", code=1)
    elif trouble == "disk":
        host.answer("^df ", PLENTY.replace("99999998", "1000000"))
    elif trouble in ("root-disk", "data-disk"):      # each alone: the copy goes to the one, and the database to the other
        host.answer("^df .*" + ("var/tmp" if trouble == "root-disk" else "var/lib/docker"), PLENTY.replace("99999998", "1000000"))
    elif trouble == "stack":
        host.answer("greatest", code=1)
    elif trouble == "no-rows":
        host.answer("greatest", "\n")
    elif trouble == "memory":
        host.put("proc/meminfo", "MemTotal: 16000000 kB\nMemAvailable: 1000000 kB\n")
    _drill(host)
    if trouble == "local-only":
        host.settings["BACKUP_S3_URI"] = ""
    done = host.run("drill")
    assert done.returncode == 2 and said in done.stderr and done.stdout == ""
    assert not any("sync" in c or "-p solace-drill" in c or " rm " in c for c in host.calls())


def test_a_restore_that_would_fill_the_disk_of_the_database_is_not_begun(host):
    """The drill's volumes are on the disk of the running database, which stops when that is full."""
    host.answer(r"^df .*var/lib/docker", PLENTY.replace("99999998", "2150000"))
    done = _drill(host).run("drill")
    assert done.returncode == 1 and "room" in done.stderr and _report(done)["failed_step"] == "room"
    assert not any("pg-restore" in call for call in host.calls()) and list((host.root / "var/tmp").iterdir()) == []


def _wait(until, timeout=15):
    end = time.monotonic() + timeout
    while not until():
        assert time.monotonic() < end
        time.sleep(0.05)


@pytest.mark.parametrize("how", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])     # SIGHUP: the session of AWS ended
def test_a_drill_that_is_broken_off_removes_what_it_made(host, how):
    host.answer("pg-restore", seconds=60)
    running = _drill(host).start("drill")
    _wait(lambda: any("pg-restore" in call for call in host.calls()))
    began = time.monotonic()
    running.send_signal(how)
    out, err = running.communicate(timeout=30)
    assert time.monotonic() - began < 15 and running.returncode == 1 and out, err
    assert json.loads(out)["failed_step"] == "restore" and json.loads(out)["left_behind"] == []
    assert list((host.root / "var/tmp").iterdir()) == []
    assert any(call.startswith("docker ps -a") for call in host.calls())


@pytest.mark.parametrize("ctrl_c", [True, False], ids=["ctrl-c", "reader-gone"])
def test_a_drill_whose_output_nobody_reads_any_more_removes_what_it_made(host, ctrl_c):
    """`drill 2>&1 | tee drill.log` and Ctrl-C: it ends tee too, and the next line of the script has no reader."""
    host.answer("pg-restore", f"restore_seconds=7 backup_id={MADE} recovered_to=2026-12-27T10:58:00Z\n", seconds=60 if ctrl_c else 1)
    host.answer("^docker volume ls ", ["", "solace-drill_postgres_data\n", ""])
    running = _drill(host).start("drill")
    _wait(lambda: any("pg-restore" in call for call in host.calls()))
    running.stdout.close()
    running.stderr.close()
    if ctrl_c:
        os.killpg(running.pid, signal.SIGINT)
    assert running.wait(timeout=30) == 1             # also when it went well: the report is lost
    assert list((host.root / "var/tmp").iterdir()) == [] and "docker volume rm solace-drill_postgres_data" in host.calls()


def test_a_second_ctrl_c_does_not_stop_the_removal(host):
    """On a terminal it also reaches the docker client that removes something, and ends it."""
    ours = "solace-drill-postgres-1\n"
    host.answer("pg-restore", seconds=60).answer("^docker ps -a", ["", ours, ours, ours, ""]).answer("^docker rm", seconds=2)
    running = _drill(host).start("drill")
    for step in ("pg-restore", "docker rm"):
        _wait(lambda s=step: any(s in call for call in host.calls()))
        os.killpg(running.pid, signal.SIGINT)
    out, err = running.communicate(timeout=30)
    assert running.returncode == 1 and out, err
    assert json.loads(out)["failed_step"] == "restore" and json.loads(out)["left_behind"] == []
    assert host.calls("docker rm") == ["docker rm -f -v solace-drill-postgres-1"] * 2 and list((host.root / "var/tmp").iterdir()) == []


def test_a_signal_in_the_moment_in_which_a_step_begins_ends_the_step_too(host):
    """Otherwise docker goes on making containers and volumes after the drill has cleaned up."""
    _drill(host)
    docker = host.bin / "docker"
    docker.unlink()
    docker.write_text(f"""#!/bin/sh
case "$*" in *pg-restore*) kill -TERM $PPID; echo $$ >>"{host.bin}/step"; exec sleep 25 ;; esac
exec "{host.bin}/recorded/docker" "$@"
""", encoding="utf-8")
    docker.chmod(0o755)
    (host.bin / "recorded").mkdir()
    (host.bin / "recorded/docker").symlink_to("../recorder")
    (host.bin / "sleep").unlink()
    # a busy host: the shell comes to its next line only after the step has begun
    text = host.script.read_text(encoding="utf-8")
    assert text.count('    "$@" &\n') == 1
    host.script.write_text(text.replace('    "$@" &\n', '    "$@" &\n    sleep 1\n'), encoding="utf-8")
    began = time.monotonic()
    out, err = host.start("drill").communicate(timeout=60)
    assert time.monotonic() - began < 20 and json.loads(out)["failed_step"] == "restore", err
    with pytest.raises(ProcessLookupError):
        os.kill(int((host.bin / "step").read_text()), 0)


def test_a_second_drill_beside_the_first_touches_nothing(host):
    host.answer("pg-restore", seconds=60)
    first = _drill(host).start("drill")
    _wait(lambda: any("pg-restore" in call for call in host.calls()))
    before, copies = len(host.calls("docker", "recorder-aws")), list((host.root / "var/tmp").iterdir())
    second = host.run("drill")
    assert second.returncode == 2 and "another drill" in second.stderr
    assert not [c for c in host.calls("docker", "recorder-aws")[before:] if "config" not in c]
    assert list((host.root / "var/tmp").iterdir()) == copies and first.poll() is None
    first.terminate()
    first.communicate(timeout=30)


def test_a_drill_names_what_an_earlier_one_left_and_does_not_remove_it(host):
    """It was killed without a chance to clean up, or somebody does the drill by hand: a person decides."""
    host.answer(r"^docker volume ls ", "solace-drill_postgres_data\n")
    copy = host.root / "var/tmp/solace-drill.Ab12"
    copy.mkdir()
    done = _drill(host).run("drill")
    assert done.returncode == 2 and copy.is_dir() and not any(" rm" in call for call in host.calls("docker"))
    assert "docker volume rm solace-drill_postgres_data" in done.stderr and f"rm -rf {copy}" in done.stderr


def test_a_drill_says_what_it_could_not_remove(host):
    host.answer(r"^docker volume ls ", ["", "solace-drill_postgres_data\n"])
    host.answer(r"^docker volume rm", code=1)
    done = _drill(host).run("drill")
    assert done.returncode == 1 and _report(done)["left_behind"] == ["volume solace-drill_postgres_data"] and _report(done)["passed"] is False
    assert "docker volume rm solace-drill_postgres_data" in done.stderr


# the drill against a real Postgres, with a directory in place of the bucket ---------------------------------------

BACKUP_FILE = "docker-compose.backup.yml"
SCHEMA = """
CREATE TABLE users (id int, created_at timestamptz); CREATE TABLE consent_records (id int, granted_at timestamptz);
CREATE TABLE memory_records (id int, created_at timestamptz); CREATE TABLE crisis_alerts (id int, opened_at timestamptz);
CREATE TABLE audit_events (chain_seq bigint, event_hash char(64), occurred_at timestamptz);
INSERT INTO users SELECT g, now() - interval '1 day' FROM generate_series(1, 5) g;
INSERT INTO consent_records SELECT g, now() - interval '1 day' FROM generate_series(1, 7) g;
INSERT INTO memory_records SELECT g, now() - interval '2 hours' FROM generate_series(1, 100) g;
INSERT INTO crisis_alerts VALUES (1, now() - interval '3 hours');
INSERT INTO audit_events SELECT g, repeat(md5(g::text), 2), now() - interval '1 hour' FROM generate_series(1, 20) g"""


def test_the_tables_of_the_drill_are_those_of_the_product():
    named = dict(re.findall(r"^ *([a-z_]+):([a-z_]+)$", re.search(r"^TABLES=\"(.*?)\"", SCRIPT.read_text(encoding="utf-8"), re.S | re.M)[1], re.M))
    made = dict(re.findall(r"CREATE TABLE (\w+) \((?:[^;]*, )?(\w+) timestamptz\)", SCHEMA))
    assert named == made and {"audit_events", "crisis_alerts", "users"} <= set(named)
    migrations = "\n".join(p.read_text(encoding="utf-8") for p in (REPO / "migrations/versions").glob("*.py"))
    for table, column in named.items():
        body = re.search(rf"(?:CREATE TABLE |create_table\(\s*\"){table}\b(.*?)\n    \)", migrations, re.S)[1]
        assert re.search(rf"\b{column}\b|_model_columns\(\)|_base_columns\(\)|_timestamp_columns\(\)", body), table


@pytest.fixture
def live(tmp_path):
    """Postgres and the backup agent of the strict stack, under a name of their own, and the script moved to them."""
    host = Host(tmp_path / "host")
    settings = host.root / "etc/solace/staging.env"
    strict_env_file(settings)
    secret_files = settings.parent / "secrets"
    assert gen_certs(["--out", str(secret_files), "--san", "postgres"]) == 0
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    name = f"solace-deploytest-{secrets.token_hex(4)}"
    gid = str((secret_files / "key-ids.json").stat().st_gid)
    # the agent gets the "bucket" as its directory, and the script an address of which `aws` knows the directory
    with settings.open("a", encoding="utf-8") as handle:
        handle.write(f"\nENVIRONMENT=staging\nSOLACE_SECRETS_GID={gid}\nBACKUP_TARGET_DIR={bucket}\n"
                     f"SOLACE_IMAGE_TAG={os.environ.get('SOLACE_IMAGE_TAG') or 'dev'}\n")
    project = ComposeProject(name, settings, files=[*PROFILES["strict"], "docker-compose.observability.yml", BACKUP_FILE])
    text = (HOST / "solace-host.sh").read_text(encoding="utf-8")
    text = re.sub(r"^PROJECT=solace$", f"PROJECT={name}", text, flags=re.M)
    text = re.sub(r"^DRILL=solace-drill$", f"DRILL={name}-drill", text, flags=re.M)
    text = re.sub(r"/opt/solace\b(?!-)", str(REPO), text).replace("/opt/solace-staging-ready", f"{host.root}/opt/solace-staging-ready")
    text = re.sub(r"(?<![\w$}])/(?:etc|run|var/tmp)\b(?!/secrets)", lambda m: f"{host.root}{m[0]}", text)
    host.script.write_text(text, encoding="utf-8")
    for fake in ("docker", "df", "sleep"):
        (host.bin / fake).unlink()
    (host.bin / "aws").unlink()
    (host.bin / "aws").write_text(f"""#!/bin/sh
case "$1 $2 $3" in
    "s3 ls {URI}/") echo "Total Size: $(du -sb {bucket} | cut -f1)" ;;
    "s3 sync {URI}") cp -r {bucket}/. "$4" ;;
    *) exit 9 ;;
esac
""", encoding="utf-8")
    (host.bin / "aws").chmod(0o755)
    host.drill = f"{name}-drill"
    try:
        yield host, project, bucket
    finally:
        project.down()
        ComposeProject(host.drill, settings, files=project.files).down()


def _things(project):
    """Every container, volume and network of a project."""
    found = []
    for kind in (["ps", "-a", "--no-trunc"], ["volume", "ls"], ["network", "ls", "--no-trunc"]):
        found += subprocess.run(["docker", *kind, "-q", "--filter", f"label=com.docker.compose.project={project}"],  # noqa: S603, S607
                                capture_output=True, text=True, timeout=60, check=True).stdout.split()
    return sorted(found)


@pytest.mark.integration
@pytest.mark.e2e
def test_a_real_drill_restores_beside_the_running_database(live):
    host, project, bucket = live
    project.up(["postgres", "pg-backup"])
    project.execute(SCHEMA)
    segment = project.psql("SELECT pg_walfile_name(pg_switch_wal()) AS f")[0][0]
    _wait((bucket / "wal" / f"{segment}.gpg").exists, timeout=120)
    # a change that is not in the bucket: the drill has to say how much would be lost
    project.execute("INSERT INTO audit_events VALUES (21, repeat('b', 64), now())")
    before, files = _things(project.name), sorted(str(p) for p in bucket.rglob("*") if p.is_file())
    count = project.psql("SELECT count(*) AS c, pg_current_wal_lsn()::text AS l FROM users")

    env = host.env(BACKUP_S3_URI=URI, SSL_CERT_FILE="")
    began = time.monotonic()
    done = subprocess.run(["bash", str(host.script), "drill"], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,  # noqa: S603, S607
                          timeout=900, check=False)
    took = time.monotonic() - began
    print(done.stdout, done.stderr[-1500:])
    assert done.returncode == 0, done.stderr[-3000:]
    report = json.loads(done.stdout)
    assert report["passed"] is True and report["audit_tip_matches"] is True and report["left_behind"] == []
    assert 0 < report["rpo_seconds"] <= 900
    # whole seconds: this small restore can take less than one
    assert 0 <= report["restore_seconds"] <= report["rto_seconds"] <= took + 1 and report["rto_seconds"] > 0
    assert report["counts"]["memory_records"] == {"live": 100, "restored": 100} and report["counts"]["users"]["restored"] == 5
    # the running stack, its data and the "bucket" are what they were
    assert _things(project.name) == before and _things(host.drill) == []
    assert project.psql("SELECT count(*) AS c, pg_current_wal_lsn()::text AS l FROM users")[0][0] == count[0][0]
    assert set(files) <= {str(p) for p in bucket.rglob("*") if p.is_file()}

    # broken off while Postgres replays: nothing of it stays, and nothing of the stack goes
    running = subprocess.Popen(["bash", str(host.script), "drill"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,  # noqa: S603, S607
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    _wait(lambda: _things(host.drill), timeout=120)
    running.terminate()
    out, err = running.communicate(timeout=120)
    assert running.returncode == 1 and json.loads(out)["left_behind"] == [], err[-2000:]
    assert _things(host.drill) == [] and _things(project.name) == before
    assert list((host.root / "var/tmp").iterdir()) == []

    # and with Ctrl-C on a terminal, twice: it reaches every process of the drill, and `tee`, so that nobody reads its output any more
    running = subprocess.Popen(["bash", str(host.script), "drill"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,  # noqa: S603, S607
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    _wait(lambda: _things(host.drill), timeout=120)
    running.stdout.close()
    running.stderr.close()
    for _ in range(2):
        os.killpg(running.pid, signal.SIGINT)
        time.sleep(1)
    assert running.wait(timeout=120) == 1
    assert _things(host.drill) == [] and _things(project.name) == before
    assert list((host.root / "var/tmp").iterdir()) == []


# --- the heartbeat ------------------------------------------------------------------------------------------------

LOGIN = ("synthetic-user", "synthetic-relay-password")


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    out = tmp_path_factory.mktemp("tls")
    assert gen_certs(["--out", str(out), "--san", "localhost"]) == 0
    return out


class Relay:
    """A small SMTP relay: STARTTLS or TLS from the start, and one login. It counts the logins and the mails."""

    def __init__(self, certificate, *, implicit=False, offers_tls=True, accepts=True):
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.load_cert_chain(certificate / "server.crt", certificate / "server.key")
        self.implicit, self.offers_tls, self.accepts = implicit, offers_tls, accepts
        self.logins, self.mails, self.clear = 0, 0, 0
        self._listen = socket.create_server(("127.0.0.1", 0))
        self.port = self._listen.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                client, _ = self._listen.accept()
            except OSError:
                return
            with contextlib.suppress(OSError):
                self._talk(client)
            client.close()

    def _talk(self, client):
        client.settimeout(10)
        safe = self.implicit
        if safe:
            client = self.context.wrap_socket(client, server_side=True)
        lines = client.makefile("rb")

        def say(text):
            client.sendall(text.encode() + b"\r\n")

        say("220 relay")
        while line := lines.readline().decode().strip():
            word = line.split()[0].upper()
            if word == "EHLO":
                say("250-relay\r\n250-AUTH PLAIN\r\n250 STARTTLS" if self.offers_tls and not safe else "250-relay\r\n250 AUTH PLAIN")
            elif word == "STARTTLS":
                say("220 go")
                client, safe = self.context.wrap_socket(client, server_side=True), True
                lines = client.makefile("rb")
            elif word == "AUTH":
                self.clear += not safe
                good = base64.b64decode(line.split()[2]).decode().split("\0")[1:] == list(LOGIN) and self.accepts
                self.logins += good
                say("235 ok" if good else f"535 refused for {LOGIN[0]}")
            elif word in ("MAIL", "RCPT", "DATA"):
                self.mails += 1
                say("550 no")
            elif word == "QUIT":
                say("221 bye")
                return
            else:
                say("250 ok")

    def close(self):
        with contextlib.suppress(OSError):           # accept() would keep the port open
            self._listen.shutdown(socket.SHUT_RDWR)
        self._listen.close()


class Site:
    """https://localhost:<port>, which answers /live."""

    def __init__(self, certificate):
        site = self
        self.status, self.asked = 200, []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                site.asked.append(self.path)
                self.send_response(site.status if self.path == "/live" else 200)    # so a redirect leads to a good page
                self.send_header("Location", "/elsewhere")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *_):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certificate / "server.crt", certificate / "server.key")
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.name = f"localhost:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _rules(age=5, health="ok"):
    at = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=age)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    return json.dumps({"status": "success", "data": {"groups": [{"name": "g", "lastEvaluation": at, "rules": [{"health": health}]}]}})


def _metrics(failed):
    return (f'# TYPE alertmanager_notifications_failed_total counter\nalertmanager_notifications_failed_total{{integration="email",reason="other"}} {failed}\n'
            'alertmanager_notifications_failed_total{integration="email",reason="serverError"} 0\n'
            'alertmanager_notifications_failed_total{integration="slack",reason="other"} 7\n')


# The heartbeat on a full disk: it can write nothing into a file, and the commands that it calls can.
FULL_DISK = """
import resource, runpy, subprocess, sys
run, (_, most) = subprocess.run, resource.getrlimit(resource.RLIMIT_FSIZE)
room = lambda size: resource.setrlimit(resource.RLIMIT_FSIZE, (size, most))
subprocess.run = lambda *a, **k: run(*a, preexec_fn=lambda: room(most), **k)
room(0)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class Beat:
    """The heartbeat on a host whose relays and sites are small servers of this process."""

    def __init__(self, host, certificate):
        self.host, self.certificate = host, certificate
        self.crisis, self.alerts = Relay(certificate), Relay(certificate, implicit=True)
        self.api, self.auth = Site(certificate), Site(certificate)
        self.rules, self.ready, self.metrics = _rules(), 0, _metrics(0)
        self.user = dict.fromkeys(("EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD", "ALERTMANAGER_SMTP_PASSWORD"), LOGIN[1]) | {
            "EMAIL_SMTP_USERNAME": LOGIN[0]}
        self.mode, self.alert_user, self.model_code = "starttls", LOGIN[0], 0
        self.sent_code, self.relay_host, self.rebooted = 0, "localhost", False

    def close(self):
        for server in (self.crisis, self.alerts, self.api, self.auth):
            server.close()

    def model(self):
        files = {name: str(self.host.put(f"run/secrets/staging/{name}", f"{value}\n")) for name, value in self.user.items()}
        if self.rebooted:                            # /run is in memory
            shutil.rmtree(self.host.root / "run/secrets/staging")
        return {"services": {
            "notification-service": {"environment": {"EMAIL_SMTP_HOST": self.relay_host, "EMAIL_SMTP_PORT": str(self.crisis.port),
                                                     "EMAIL_SMTP_TLS_MODE": self.mode}},
            "alertmanager": {"environment": {"ALERTMANAGER_SMTP_SMARTHOST": f"{self.relay_host}:{self.alerts.port}",
                                             "ALERTMANAGER_SMTP_USERNAME": self.alert_user, "ALERTMANAGER_SMTP_REQUIRE_TLS": "true"}},
            "caddy": {"environment": {"CADDY_API_SITE": self.api.name, "CADDY_AUTH_SITE": self.auth.name}}},
            "configs": {name: {"file": path} for name, path in files.items()}}

    def run(self, *args, full=False):
        self.host.rules = [[r"config --format json", json.dumps(self.model()), self.model_code, 0],
                           [r"exec -T prometheus wget .*localhost:9090/api/v1/rules", self.rules, 0 if self.rules else 1, 0],
                           [r"exec -T prometheus wget .*alertmanager:9093/-/ready", "OK", self.ready, 0],
                           [r"exec -T prometheus wget .*alertmanager:9093/metrics", self.metrics, 0 if self.metrics else 1, 0],
                           [r"^aws ", "", self.sent_code, 0]]
        # 465 means TLS from the start, and the small relay cannot have that port
        text = self.host.moved(HEARTBEAT.read_text(encoding="utf-8")).replace('"465"', f'"{self.alerts.port}"')
        self.host.heartbeat.write_text(text, encoding="utf-8")
        (self.host.bin / "calls").unlink(missing_ok=True)
        start = ["-c", FULL_DISK] if full else []
        done = subprocess.run([sys.executable, *start, str(self.host.heartbeat), *args], capture_output=True, text=True, timeout=120, check=False,  # noqa: S603
                              env=self.host.env(SSL_CERT_FILE=str(self.certificate / "postgres-ca.crt")))
        print(done.stdout, done.stderr)
        assert "Traceback" not in done.stderr
        return done

    def sent(self):
        """The metrics that went out, after a look that AWS would take the call."""
        call, = self.host.calls("aws")
        found = re.fullmatch(r"aws cloudwatch put-metric-data --region us-east-1 --namespace SolaceStaging --metric-data (\[.*\])", call)
        data = json.loads(found[1])
        shape = ServiceModel(Loader().load_service_model("cloudwatch", "service-2")).operation_model("PutMetricData").input_shape
        assert not ParamValidator().validate({"Namespace": "SolaceStaging", "MetricData": data}, shape).has_errors()
        assert all(d["Dimensions"] == [{"Name": "Stack", "Value": "solace-staging"}] for d in data)
        return {d["MetricName"]: d["Value"] for d in data}


GOOD = {"AlertPathOk": 1, "MailRelayOk": 1, "EdgeOk": 1}


def _explained(done, alarm):
    """Every reason that the heartbeat gives for an alarm is in the section of this alarm."""
    metric = {"alert-path": "AlertPathOk", "mail-relay": "MailRelayOk", "edge": "EdgeOk"}[alarm]
    found, = re.findall(rf"^{metric}=0: (.*)$", re.sub(r"/\S*/root(?=/etc/)", "", done.stdout), re.M)
    reasons = {re.sub(r"^the (?:relay of the \w+ mails|alert mails|settings of the stack): ", "", reason) for reason in found.split("; ")}
    section = _section(ALERTING, f"solace-staging-watch-{alarm}")
    assert [reason for reason in reasons if f"`{reason}`" not in section] == [], section
    return True


@pytest.fixture
def beat(host, certificate):
    beat = Beat(host, certificate)
    yield beat
    beat.close()


def test_a_good_heartbeat_sends_three_ones(beat):
    done = beat.run()
    assert done.returncode == 0 and beat.sent() == GOOD
    # both relays were asked, no mail was sent, and no login went over an open line
    assert (beat.crisis.logins, beat.alerts.logins) == (1, 1) and beat.crisis.mails == beat.alerts.mails == 0
    assert beat.crisis.clear == 0 and beat.api.asked == ["/live"] and beat.auth.asked == ["/live"]


@pytest.mark.parametrize("trouble", ["rules-old", "rules-never", "no-rules", "rule-broken", "prometheus-down", "alertmanager-down"])
def test_the_alert_path_is_broken(beat, trouble):
    if trouble == "alertmanager-down":
        beat.ready = 1
    else:
        beat.rules = {"rules-old": _rules(130), "rules-never": re.sub(r"\d{4}-[^\"]*Z", "0001-01-01T00:00:00Z", _rules()),
                      "no-rules": '{"data": {"groups": []}}', "rule-broken": _rules(health="err"), "prometheus-down": ""}[trouble]
    done = beat.run()
    assert done.returncode == 0 and beat.sent() == GOOD | {"AlertPathOk": 0} and _explained(done, "alert-path")


@pytest.mark.parametrize("trouble", ["crisis-down", "alerts-down", "crisis-refuses", "alerts-refuses", "no-starttls", "no-login",
                                     "other-certificate", "mode", "other-mode"])
def test_a_mail_relay_is_broken(beat, trouble, tmp_path):
    if trouble.endswith("-down"):
        (beat.crisis if trouble == "crisis-down" else beat.alerts).close()
    elif trouble.endswith("-refuses"):
        (beat.crisis if trouble == "crisis-refuses" else beat.alerts).accepts = False
    elif trouble == "no-starttls":
        beat.crisis.offers_tls = False
    elif trouble == "no-login":
        beat.user["EMAIL_SMTP_USERNAME"] = ""
    elif trouble == "mode":
        beat.mode = "none"
    elif trouble == "other-mode":
        beat.mode = "tls"
    else:
        assert gen_certs(["--out", str(tmp_path / "other"), "--san", "localhost"]) == 0
        beat.crisis = Relay(tmp_path / "other")
    done = beat.run()
    assert done.returncode == 0 and beat.sent() == GOOD | {"MailRelayOk": 0}
    assert beat.crisis.clear == 0
    assert _explained(done, "mail-relay")


def test_a_host_without_dns_says_so(beat):
    beat.relay_host = beat.api.name = "nobody.invalid"
    done = beat.run()
    assert beat.sent() == GOOD | {"MailRelayOk": 0, "EdgeOk": 0}
    assert done.stdout.count("gaierror: the name was not found (DNS)") == 3 and "nobody.invalid" not in done.stdout
    assert _explained(done, "mail-relay") and _explained(done, "edge")


def test_after_a_reboot_every_section_leads_to_the_secrets(beat):
    """AWS reboots a host by itself. The secrets were in memory, and the stack waits for them (DEPLOY.md 6.5)."""
    beat.rebooted, beat.rules, beat.ready, beat.metrics = True, "", 1, ""
    beat.api.name = "localhost:1"
    done = beat.run()
    assert beat.sent() == dict.fromkeys(GOOD, 0) and done.stdout.count("FileNotFoundError") == 2
    for alarm in ("alert-path", "mail-relay", "edge"):
        assert _explained(done, alarm)
        section = " ".join(_section(ALERTING, f"solace-staging-watch-{alarm}").split())
        assert re.search(r"[Aa]fter a reboot this is normal: run `solace-host\.sh unlock`, then `first-start` \(DEPLOY\.md 6\.5\)", section), alarm


def test_every_reason_of_the_heartbeat_is_in_the_runbook():
    """Also those that no case here brings about."""
    tree = ast.parse(HEARTBEAT.read_text(encoding="utf-8"))
    said = {name: {call.args[0].value for call in ast.walk(function) if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "Broken"
                   and isinstance(call.args[0], ast.Constant)} for function in tree.body if isinstance(function, ast.FunctionDef)
            for name in [function.name]}
    said = {name: texts for name, texts in said.items() if texts}
    alarms = {"compose": "alert-path", "alert_path": "alert-path", "crisis_relay": "mail-relay", "alert_relay": "mail-relay",
              "failed_mails": "mail-relay", "edge": "edge"}
    assert set(said) == set(alarms)
    assert [text for name, texts in said.items() for text in texts if f"`{text}`" not in _section(ALERTING, f"solace-staging-watch-{alarms[name]}")] == []
    for alarm in ("alert-path", "mail-relay", "edge"):
        section = _section(ALERTING, f"solace-staging-watch-{alarm}")
        assert "`TooLate`" in section and "`the settings of the stack`" in section, alarm
        assert "Another word" in section or "a word that is not in this list" in section, alarm


def test_an_alert_relay_without_a_login_is_only_greeted(beat):
    beat.alert_user, beat.user["ALERTMANAGER_SMTP_PASSWORD"] = "", ""
    beat.run()
    assert beat.sent() == GOOD and beat.alerts.logins == 0


def test_the_count_of_failed_alert_mails_must_not_rise(beat):
    seen = []
    # the first look has nothing to compare with; 2 after 5: Alertmanager was started again, and failed twice since
    for failed in (3, 3, 5, 5, 2, 2, 0):
        beat.metrics = _metrics(failed)
        beat.run()
        seen.append(beat.sent()["MailRelayOk"])
    assert seen == [1, 1, 0, 1, 0, 1, 1]
    for unknown in ("", "nothing about mails\n"):
        beat.metrics = unknown
        beat.run()
        assert beat.sent() == GOOD | {"MailRelayOk": 0}


def test_a_full_disk_is_no_failed_mail_and_hides_none(beat):
    count = beat.host.root / "var/lib/solace-heartbeat/failed-mails"
    seen = []
    for failed, full in ((5, False), (5, True), (9, True), (9, False), (9, False)):
        beat.metrics = _metrics(failed)
        done = beat.run(full=full)
        assert ("the count of the failed mails was not kept" in done.stdout) == full
        seen.append((beat.sent()["MailRelayOk"], int(count.read_text())))
    assert seen == [(1, 5), (1, 5), (0, 5), (0, 9), (1, 9)]
    assert "was not kept" in _section(ALERTING, "solace-staging-watch-mail-relay")


@pytest.mark.parametrize("site", ["api", "auth"])
@pytest.mark.parametrize("trouble", ["down", 502, 302])
def test_the_edge_is_broken(beat, site, trouble):
    if trouble == "down":
        getattr(beat, site).close()
        setattr(beat, site, Site(beat.certificate))
        getattr(beat, site).name = "localhost:1"
    else:
        getattr(beat, site).status = trouble
    done = beat.run()
    assert beat.sent() == GOOD | {"EdgeOk": 0} and _explained(done, "edge")


@pytest.mark.parametrize("trouble", ["compose", "settings"])
def test_a_heartbeat_that_can_ask_nothing_says_so(beat, trouble):
    beat.model_code = 1 if trouble == "compose" else 0
    if trouble == "settings":
        beat.host.put("etc/solace/production.env")
    done = beat.run()
    sent = beat.sent()
    assert sent["MailRelayOk"] == sent["EdgeOk"] == 0 and _explained(done, "alert-path")


def test_a_heartbeat_that_did_not_go_out_is_a_failed_unit(beat):
    beat.sent_code = 255
    done = beat.run()
    assert done.returncode == 1 and "CloudWatch" in done.stdout + done.stderr


def test_the_heartbeat_shows_and_sends_no_secret_and_no_text(beat):
    """The relay repeats the user name in its refusal, and a journal is read by more people than the secrets."""
    beat.crisis.accepts = beat.alerts.accepts = False
    done = beat.run()
    said = done.stdout + done.stderr + json.dumps(beat.host.seen())
    assert beat.sent()["MailRelayOk"] == 0 and "MailRelayOk=0" in done.stdout and "SMTPAuthenticationError" in done.stdout
    assert [value for value in LOGIN if value in said] == [] and "refused for" not in said


def test_a_dry_run_sends_nothing_and_keeps_no_count(beat):
    beat.metrics = _metrics(4)
    done = beat.run("--dry-run")
    assert done.returncode == 0 and beat.host.calls("aws") == [] and "EdgeOk=1" in done.stdout
    assert list((beat.host.root / "var/lib/solace-heartbeat").iterdir()) == []
    beat.api.status = 500
    assert beat.run("--dry-run").returncode == 1


def test_the_heartbeat_reads_what_the_strict_stack_really_uses(render):
    """The names of the model that the small servers stand in for."""
    stack = render("strict", fragments=["docker-compose.observability.yml"])
    text = HEARTBEAT.read_text(encoding="utf-8")
    for service in ("notification-service", "alertmanager", "caddy"):
        names = {n for n in re.findall(r'"([A-Z][A-Z_]{6,})"', text) if n in stack.container_env(service)}
        assert names, service
    for name in ("EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD", "ALERTMANAGER_SMTP_PASSWORD"):
        assert f'"{name}"' in text and "file" in stack.config["configs"][name]
    assert "9090" in text and stack.services["prometheus"]["image"].startswith("prom/prometheus")


# --- the units ----------------------------------------------------------------------------------------------------


def _unit(name):
    return (HOST / name).read_text(encoding="utf-8")


def test_the_heartbeat_comes_every_five_minutes_and_never_hangs():
    timer, service = _unit("solace-heartbeat.timer"), _unit("solace-heartbeat.service")
    # each period of the alarms gets one: on the full five minutes, and done before the next one begins
    assert "OnCalendar=*:0/5\n" in timer and "AccuracySec=1s\n" in timer and "WantedBy=timers.target\n" in timer
    limit = int(re.search(r"^TimeoutStartSec=(\d+)$", service, re.M)[1])
    assert limit < 300 and "Type=oneshot\n" in service
    assert "ExecStart=/usr/bin/python3 /opt/solace/deploy/host/heartbeat.py\n" in service
    assert "StateDirectory=solace-heartbeat\nStateDirectoryMode=0700\n" in service
    text = HEARTBEAT.read_text(encoding="utf-8")
    check, docker, aws = (int(re.search(rf"^{name} = (\d+)", text, re.M)[1]) for name in ("CHECK_SECONDS", "DOCKER_SECONDS", "SEND_SECONDS"))
    assert 3 * check + docker + aws <= limit
    watch = (REPO / "infrastructure/aws-staging/solace-staging-watch.yaml").read_text(encoding="utf-8")
    assert set(re.findall(r"MetricName: (\w+)", watch)) == set(GOOD) and watch.count("Period: 300\n") >= 3


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="needs systemd-analyze")
def test_systemd_understands_the_units(tmp_path):
    for name in ("solace-heartbeat.timer", "solace-heartbeat.service"):
        (tmp_path / name).write_text(_unit(name).replace("/opt/solace/deploy/host/heartbeat.py", str(HEARTBEAT)), encoding="utf-8")
    done = subprocess.run(["systemd-analyze", "verify", str(tmp_path / "solace-heartbeat.timer"), str(tmp_path / "solace-heartbeat.service")],  # noqa: S603, S607
                          capture_output=True, text=True, timeout=60, check=False)
    assert "solace-heartbeat" not in done.stdout + done.stderr, done.stderr


def test_the_heartbeat_needs_nothing_but_the_python_of_the_host():
    imports = set(re.findall(r"^(?:import|from) (\w+)", HEARTBEAT.read_text(encoding="utf-8"), re.M))
    assert imports - set(sys.stdlib_module_names) - {"__future__"} == set()


# --- the documents ------------------------------------------------------------------------------------------------


def test_the_alarm_mails_lead_to_a_section():
    for alarm in ("alert-path", "mail-relay", "edge"):
        part = _section(ALERTING, f"solace-staging-watch-{alarm}")
        assert "solace-host.sh check" in part and "journalctl -u solace-heartbeat" in part, alarm
    assert "phone" in _section(ALERTING, "solace-staging-watch-mail-relay")
    blind = _section(ALERTING, "What alerting cannot see")
    assert "Nothing reports that Prometheus, Alertmanager or the mail relay is down" not in blind and "solace-staging-watch" in blind


def test_the_backup_runbook_has_the_drill_from_the_bucket():
    part = _section(BACKUP_RUNBOOK, "The drill, every month")
    assert "bash /opt/solace/deploy/host/solace-host.sh drill" in part
    for name in ("rpo_seconds", "rto_seconds", "left_behind", "audit_tip_matches"):
        assert f"`{name}`" in part, name
    limits = (REPO / "docs/KNOWN-LIMITATIONS.md").read_text(encoding="utf-8")
    assert "until it is deployed and its mail is confirmed, nobody is told" in " ".join(limits.split())


# --- the host's own system ----------------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.e2e
def test_the_scripts_run_on_amazon_linux(tmp_path, certificate):
    """Unmoved, in the places of the host, with its bash, its tools and its Python 3.9. The image has no systemd and no
    util-linux, so their commands are recorders too."""
    host = Host(tmp_path / "host")
    (host.bin / "root.json").write_text('"/"', encoding="utf-8")
    for name in ("flock",):
        (host.bin / name).symlink_to("recorder")
    beat = Beat(host, certificate)
    try:
        model = json.loads(json.dumps(beat.model()).replace(str(host.root), ""))
        host.settings["BACKUP_TARGET_DIR"] = "/mnt/solace-backup/postgres"
        _drill(host.answer(EVENTS, ""))
        aws = (host.bin / "aws").read_text(encoding="utf-8").replace(str(host.bin), "/recorders")
        (host.bin / "aws").write_text(aws, encoding="utf-8")
        host.answer("config --format json", json.dumps(model)).answer("api/v1/rules", _rules(-3600)).answer("9093/metrics", _metrics(0))
        host.env()
        secrets_dir = host.root / "run/secrets/staging"
        steps = f"""
set -eu
mkdir -p /etc/solace /etc/systemd/system /run/secrets /mnt /var/lib/docker /var/lib/solace-heartbeat
cp -r /given/staging /run/secrets/
echo ENVIRONMENT=staging >/etc/solace/staging.env
echo Environment=COMPOSE_ENV_FILES=/etc/solace/staging.env >/etc/systemd/system/solace-audit-verify.service
touch /opt/solace-staging-ready
sh=/opt/solace/deploy/host/solace-host.sh
python3 --version
bash -n $sh
bash $sh first-start
test "$(cat /opt/solace/deploy/host/solace-heartbeat.timer)" = "$(cat /etc/systemd/system/solace-heartbeat.timer)"
bash $sh drill >/tmp/report
python3 -m json.tool /tmp/report
test -z "$(ls -A /var/tmp)"
sed 's/"465"/"{beat.alerts.port}"/' /opt/solace/deploy/host/heartbeat.py >/tmp/heartbeat.py
SSL_CERT_FILE=/ca.crt python3 /tmp/heartbeat.py
mkdir -p /run/solace-age && echo {KEY} >/run/solace-age/key.txt
if bash $sh unlock </dev/null; then exit 1; fi
test ! -e /run/solace-age
"""
        done = subprocess.run(["docker", "run", "--rm", "-i", "--network", "host", "-v", f"{HOST}:/opt/solace/deploy/host:ro",  # noqa: S603, S607
                               "-v", f"{host.root}/opt/solace/deploy/secrets:/opt/solace/deploy/secrets:ro", "-v", f"{secrets_dir}:/given/staging:ro",
                               "-v", f"{host.bin}:/recorders", "-v", f"{certificate}/postgres-ca.crt:/ca.crt:ro",
                               "-e", "PATH=/recorders:/usr/local/bin:/usr/bin:/bin", "--name", f"ws05f5-{uuid.uuid4().hex[:8]}",
                               AMAZON_LINUX, "bash", "-c", steps], capture_output=True, text=True, timeout=600, check=False,
                              stdin=subprocess.DEVNULL)
        print(done.stdout, done.stderr)
        assert done.returncode == 0, done.stderr[-3000:]
        assert "Python 3.9." in done.stdout and '"passed": true' in done.stdout
        for name in GOOD:
            assert f"{name}=1" in done.stdout, name
        assert KEY not in done.stdout + done.stderr
    finally:
        beat.close()


# --- the reserve for a full disk (WS-03.F11) ----------------------------------------------------------------------


@pytest.mark.parametrize("state,made", [("none", True), ("there", False), ("no-room", False)])
def test_the_first_start_makes_the_reserve_once_and_only_when_there_is_room(host, state, made):
    if state != "there":
        (host.root / "var/lib/docker/solace-reserve").unlink()
    if state == "no-room":
        host.answer("^df .*var/lib/docker", PLENTY.replace("99999998", "9000000"))
    done = host.rendered().run("first-start")
    assert done.returncode == 0, done.stderr
    assert host.calls("fallocate") == (["fallocate -l 2G /var/lib/docker/solace-reserve"] if made else [])


def test_a_reserve_that_cannot_be_made_stops_no_start_and_leaves_no_half(host):
    reserve = host.root / "var/lib/docker/solace-reserve"
    reserve.write_text("")                           # what a broken off one can leave
    done = host.answer("^fallocate", code=1).rendered().run("first-start")
    assert done.returncode == 0 and "the reserve of the data volume could not be made" in done.stderr and not reserve.exists()


def test_the_check_says_when_the_reserve_is_gone(host):
    assert re.search(r"^ok +the reserve", host.rendered().run("check").stdout, re.M)
    (host.root / "var/lib/docker/solace-reserve").unlink()
    done = host.run("check")
    assert done.returncode == 1 and re.search(r"^NOT OK +the reserve", done.stdout, re.M), done.stdout


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
def test_a_round_under_nohup_outlives_a_hang_up_and_its_scripts_can_trap_one():
    """tests/deploy/conftest.py gives the scripts back the signals that a background shell and nohup ignore; the round itself
    must not end at the hang-up that nohup is there for."""
    code = ("import os, signal, subprocess\n"
            "signal.signal(signal.SIGHUP, signal.SIG_IGN)\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "import tests.deploy.conftest\n"
            "os.kill(os.getpid(), signal.SIGHUP)\n"
            "print(subprocess.run(['grep', 'SigIgn', '/proc/self/status'], capture_output=True, text=True).stdout)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-500:]
    ignored = int(done.stdout.split()[1], 16)
    assert not ignored & (1 << signal.SIGHUP - 1 | 1 << signal.SIGINT - 1)
