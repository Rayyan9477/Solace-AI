"""WS-04.F6: what the documented compose commands really do, with the compose files and the compose of this repository."""
from __future__ import annotations

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import uuid

import pytest
import yaml

from tests.deploy.conftest import PROFILES, REPO, ComposeProject, _scrubbed_env, strict_env_file
from tests.deploy.test_mvp_352_deploy_runbook import DUMMY_IMAGE

DOCS = [*sorted(p.relative_to(REPO).as_posix() for p in (REPO / "docs/runbooks").glob("*.md")),
        "infrastructure/aws-staging/DEPLOY.md", "docs/STAGING-BRINGUP.md"]
SCRIPTS = ["deploy/host/solace-host.sh", "deploy/aws/stacks.py"]
LIST = {"kind": "solace-restore-list", "format": 1, "since": "2026-12-25T09:30:00+00:00", "written_at": "2026-12-25T10:00:00+00:00",
        "erased": [], "credentials": [], "staff": [], "care_teams": [], "consents": [], "alerts": [], "events": []}


def _read(name):
    return (REPO / name).read_text(encoding="utf-8")


def _runs(name):
    """Every ``docker compose run`` of a file, without what the shell does with its output."""
    return [" ".join(found.split()) for found in re.findall(
        r"docker compose (?:-p \S+ )?run (?:[^\n`|<>)&;]|<[A-Z_]+>)+", _read(name).replace("\\\n", " "))]


# --- the build log is no part of the answer (HUNT-operations-1) ----------------------------------------------------


@pytest.mark.parametrize("name", [*DOCS, *SCRIPTS])
def test_every_documented_run_keeps_the_build_log_out_of_its_output(name):
    """`pull_policy: build` builds before every run, and buildx prints its log to stdout, also when every layer is cached."""
    assert [run for run in _runs(name) if "--quiet-build" not in run] == []


def test_the_search_finds_the_commands():
    assert len(_runs("docs/runbooks/backup-restore.md")) > 15 and len(_runs("docs/runbooks/deploy.md")) > 5
    assert all(_runs(name) for name in ("infrastructure/aws-staging/DEPLOY.md", "docs/STAGING-BRINGUP.md", *SCRIPTS))


SAYS = json.dumps(LIST, indent=1) + "\n"


class _Host:
    """The four files of the strict stack, with a tiny image in the place of every one that the commands build."""

    def __init__(self, tmp_path):
        self.name = f"ws04f6-{secrets.token_hex(4)}"
        context = tmp_path / "context"
        context.mkdir()
        (context / "say.json").write_text(SAYS, encoding="utf-8")
        (context / "say").write_text("#!/bin/sh\ncat /say.json\n", encoding="utf-8")
        (context / "Dockerfile").write_text(
            f"FROM {DUMMY_IMAGE}\nCOPY say.json /say.json\nCOPY --chmod=0755 say /usr/local/bin/python\n"
            "COPY --chmod=0755 say /usr/local/bin/solace-backup-cli\nCOPY --chmod=0755 say /usr/local/bin/solace-restore\n"
            "ENTRYPOINT []\n", encoding="utf-8")
        build = {"build": {"context": str(context), "dockerfile": "Dockerfile"}}
        images = tmp_path / "images.json"
        images.write_text(json.dumps({"services": {s: build for s in ("user-service", "pg-backup", "pg-restore", "backup", "migrate")}}),
                          encoding="utf-8")
        env_file = tmp_path / "stack.env"
        target = tmp_path / "backups"
        target.mkdir()
        strict_env_file(env_file)
        with env_file.open("a", encoding="utf-8") as handle:
            handle.write(f"BACKUP_TARGET_DIR={target}\n")
        for tls in ("postgres-ca.crt", "server.crt", "server.key"):
            (tmp_path / "secrets" / tls).write_text("synthetic", encoding="utf-8")
        files = [*PROFILES["strict"], "docker-compose.observability.yml", "docker-compose.backup.yml", str(images)]
        self.project = ComposeProject(self.name, env_file, files=files, secrets_dir=tmp_path / "secrets")
        self.env = _scrubbed_env() | {"COMPOSE_FILE": ":".join(str(REPO / f) for f in files), "COMPOSE_ENV_FILES": str(env_file),
                                      "COMPOSE_PROJECT_NAME": self.name, "SOLACE_IMAGE_TAG": self.name}
        self.images = ("user-service", "pg-backup", "migrate")

    def bash(self, script):
        return subprocess.run(["bash", "-c", script], env=self.env, cwd=REPO, stdin=subprocess.DEVNULL,  # noqa: S603, S607
                              capture_output=True, text=True, timeout=600, check=False)

    def close(self):
        os.environ["SOLACE_IMAGE_TAG"], before = self.name, os.environ.get("SOLACE_IMAGE_TAG")
        try:
            self.project.down()
        finally:
            if before is None:
                del os.environ["SOLACE_IMAGE_TAG"]
            else:
                os.environ["SOLACE_IMAGE_TAG"] = before
            for image in self.images:
                self.bash(f"docker rmi solace/{image}:{self.name}")


@pytest.fixture
def host(tmp_path):
    made = _Host(tmp_path)
    try:
        yield made
    finally:
        made.close()


# --- what is on the host starts without a registry (HUNT-runbook-commands-as-typed-1) --------------------------------


def test_no_dockerfile_asks_a_registry_for_its_frontend():
    """BuildKit looks a `# syntax=` image up at every build, also when every layer is cached: without Docker Hub nothing starts."""
    files = subprocess.run(["git", "ls-files", "*Dockerfile*"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()  # noqa: S607
    assert len(files) > 14
    assert [f for f in files if re.search(r"^\s*#\s*syntax\s*=", _read(f), re.M | re.I)] == []


class _Compose(yaml.SafeLoader):
    """Compose has tags of its own (`!reset`)."""


_Compose.add_multi_constructor("!", lambda *_: None)


def _built():
    """The services whose start builds: their own image, or that of a service that they wait for."""
    services = {}
    for name in ("docker-compose.yml", "docker-compose.observability.yml", "docker-compose.backup.yml"):
        for service, settings in yaml.load(_read(name), _Compose)["services"].items():  # noqa: S506 - a SafeLoader
            services.setdefault(service, {}).update(settings)

    def builds(service):
        return bool(services[service].get("build")) or any(map(builds, services[service].get("depends_on") or {}))

    return set(services), {service for service in services if builds(service)}


def _recreations(name):
    """``(heading, block, command)`` of every ``up --force-recreate``; ``block`` is the code in front of it, or None in the text."""
    found = []
    for part in re.split(r"^(?=#{2,4} )", _read(name), flags=re.M):
        blocks = [(m.start(1), m.end(1)) for m in re.finditer(r"^ *```bash\n(.*?)^ *```$", part, re.M | re.S)]
        for match in re.finditer(r"docker compose up(?: [\w-]+)*", part):
            if "--force-recreate" in match[0]:
                start = next((a for a, b in blocks if a <= match.start() < b), None)
                found.append((part.split("\n", 1)[0], None if start is None else part[start:match.start()], match[0]))
    return found


# a dev stack, where the images are those of the present directory
DEV = {"## Dev: your own generated secrets (optional)", "## Clean the keys out of a working-tree `.env` (owner, once)"}


def _starts_what_is_built():
    known, built = _built()
    for name in [*DOCS, "deploy/host/solace-host.sh"]:
        for heading, block, command in _recreations(name):
            services = {word for word in command.split()[3:] if not word.startswith("-")} & known
            if heading not in DEV and (not services or services & built):
                yield name, heading, block, command


def test_a_release_that_is_built_starts_without_a_build():
    """After a reboot, a restore or a changed secret the images are on the host: a start that builds first depends on a registry."""
    starts = list(_starts_what_is_built())
    assert {name for name, *_ in starts} >= {f"docs/runbooks/{one}.md" for one in ("deploy", "secrets", "backup-restore", "alerting")} | {
        "infrastructure/aws-staging/DEPLOY.md", "docs/STAGING-BRINGUP.md", "deploy/host/solace-host.sh"}
    assert [(name, heading, command) for name, heading, _, command in starts if "--no-build" not in command] == []


def test_every_start_without_a_build_names_the_release():
    """Without the tag compose takes `dev`: an old release of that name then starts, healthy, and nothing says so."""
    blocks = [(name, heading, block) for name, heading, block, _ in _starts_what_is_built() if block is not None]
    assert len(blocks) > 8
    assert [(name, heading) for name, heading, block in blocks
            if not re.search(r"^ *(export SOLACE_IMAGE_TAG=<[A-Z_]+>|docker compose build$)", block, re.M)] == []
    # in the running text the tag is beside the command
    beside = [(name, line) for name in DOCS for line in re.split(r"\n(?=\n|- |\d+\. |\*\*)", _read(name).split("\n## Dev", 1)[0])
              if re.search(r"`docker compose up -d --force-recreate --no-build`", line)]
    assert beside and [(name, line[:80]) for name, line in beside if "SOLACE_IMAGE_TAG" not in line and "eave out its last step" not in line] == []


def test_the_start_after_a_reboot_says_how_to_find_the_tag_and_what_a_missing_one_does():
    flat = " ".join(_part("infrastructure/aws-staging/DEPLOY.md", "### 6.5 ").split())
    assert "`docker compose images`" in flat and "takes the tag `dev`" in flat and re.search(r"old release[^.]*nothing says so", flat)
    assert "`No such image` means a wrong tag" not in flat
    after = flat.split("docker compose up -d --force-recreate --no-build", 1)[1]
    assert re.search(r"column `IMAGE`[^.]*tag", after)
    intro = " ".join(_part("docs/runbooks/secrets.md", "### Database passwords").split("```bash", 1)[0].split())
    assert "`SOLACE_IMAGE_TAG`" in intro and "`dev`" in intro


@pytest.mark.integration
@pytest.mark.realinfra
def test_compose_knows_the_tag_of_a_stopped_release_and_takes_dev_without_one(tmp_path):
    """The two facts that the texts rely on."""
    name = f"ws04f6-{secrets.token_hex(4)}"
    (tmp_path / "Dockerfile").write_text(f'FROM {DUMMY_IMAGE}\nARG RELEASE\nRUN echo "$RELEASE" > /release\n'
                                         'ENTRYPOINT ["sh", "-c", "cat /release; sleep 600"]\n', encoding="utf-8")
    (tmp_path / "compose.yml").write_text(json.dumps({"name": name, "services": {"a": {
        "image": name + ":${SOLACE_IMAGE_TAG:-dev}", "pull_policy": "build", "network_mode": "none", "stop_grace_period": "1s",
        "build": {"context": ".", "args": {"RELEASE": "${RELEASE:-none}"}}}}}), encoding="utf-8")

    def run(*command, **env):
        return subprocess.run(["docker", *command], cwd=tmp_path, env=_scrubbed_env() | {"SOLACE_IMAGE_TAG": ""} | env,  # noqa: S603, S607
                              capture_output=True, text=True, timeout=300, check=False)

    start = ("compose", "up", "-d", "--force-recreate", "--no-build")
    try:
        assert run("compose", "build", RELEASE="first").returncode == 0
        assert run("compose", "build", RELEASE="second", SOLACE_IMAGE_TAG="r2").returncode == 0
        assert run(*start, SOLACE_IMAGE_TAG="r2").returncode == 0
        assert run("compose", "stop").returncode == 0
        assert re.search(rf"{name}\s+r2\s", run("compose", "images").stdout)
        assert run(*start).returncode == 0
        time.sleep(1)
        assert run("compose", "logs", "--no-log-prefix", "a").stdout.strip() == "first"
        assert f"{name}:dev" in run("compose", "ps", "-a").stdout
    finally:
        run("compose", "down", "-v")
        run("rmi", f"{name}:dev", f"{name}:r2")


def test_the_runbooks_say_what_to_do_when_no_registry_answers():
    flat = " ".join(_read("docs/runbooks/backup-restore.md").split("\n## Commands", 1)[1].split("\n## ", 1)[0].split())
    [said] = re.findall(r"\*\*When a build fails[^*]*\*\*.*?(?=- `status`|```)", flat)
    for needle in ("registry", "`--pull never`", "`--no-build`", "SOLACE_IMAGE_TAG"):
        assert needle in said, needle
    start = " ".join(_read("infrastructure/aws-staging/DEPLOY.md").split("\n### 6.5 ", 1)[1].split("\n### ", 1)[0].split())
    assert re.search(r"[Aa]fter a reboot[^.]*leave the build out", start) and "`SOLACE_IMAGE_TAG`" in start


@pytest.mark.integration
@pytest.mark.realinfra
def test_an_image_that_is_on_the_host_runs_while_no_build_can(host, tmp_path):
    assert host.bash("docker compose build --quiet user-service").returncode == 0
    (tmp_path / "context/Dockerfile").write_text("# syntax=127.0.0.1:9/df:1\nFROM 127.0.0.1:9/none\n", encoding="utf-8")
    run = "docker compose run --rm --quiet-build --no-deps -T {} user-service python"
    assert host.bash(run.format("")).returncode != 0
    done = host.bash(run.format("--pull never"))
    assert (done.returncode, done.stdout) == (0, SAYS), done.stderr[-1500:]
    start = "docker compose up -d --force-recreate --no-deps {} user-service"
    assert host.bash(start.format("")).returncode != 0
    done = host.bash(start.format("--no-build"))
    assert done.returncode == 0, done.stderr[-1500:]


# --- nobody stops a running stack without reading what it says (HUNT-operations-2, HUNT-release-skew-stored-state-3) -


def _part(name, heading):
    return re.split(r"\n#{2,3} ", _read(name).split(f"\n{heading}", 1)[1], maxsplit=1)[0]


@pytest.mark.parametrize(("name", "heading", "stop"), [
    ("docs/runbooks/deploy.md", "## Rollback", "docker compose down"),
    ("docs/runbooks/deploy.md", "### When the new release keeps Postgres from starting", "Then do step 3 first"),
    ("docs/runbooks/backup-restore.md", "### Choose the point", "docker compose stop caddy"),
    ("docs/runbooks/backup-restore.md", "### Restore on the same host", "docker compose stop\n"),
    ("infrastructure/aws-staging/DEPLOY.md", "### 2.1 ", "stop the stack and the host as in section 8"),
    ("infrastructure/aws-staging/DEPLOY.md", "## 8. ", "docker compose stop && "),
])
def test_the_services_stop_in_order_and_are_read_before_the_stack_goes(name, heading, stop):
    """`down` removes the containers with their logs, and a last line can name a person whom nobody was told about."""
    before = " ".join(_part(name, heading).split(stop, 1)[0].split())
    link = "stop-the-services-in-order)"
    assert link in before, (name, heading)
    assert re.search(r"[Rr]ead\*{0,2} what they said|steps 2 and 3 of", before), (name, heading)


def test_a_stack_that_is_repaired_by_the_stop_is_stopped_in_order_too():
    """Kafka or Loki that does not run would else send the operator back, and the services would go without being read."""
    way = r"leave out (its )?step 1\b.*steps 2 and 3 all the same.*\(alerting\.md#crisiseventpublishfailures\)"
    first = " ".join(_part("docs/runbooks/deploy.md", "## Stop the services in order").split("\n1. ", 1)[1].split("\n2. ", 1)[0].split())
    exception = first.split("go no further", 1)[1]
    assert re.search(r"[Uu]nless the repair needs this stop", exception) and re.search(way.replace(r"step 1\b", "this step"), exception)
    for name, heading in (("docs/runbooks/deploy.md", "## Rollback"), ("docs/runbooks/backup-restore.md", "### Choose the point"),
                          ("docs/runbooks/backup-restore.md", "### Restore on the same host")):
        text = " ".join(_part(name, heading).split())
        assert re.search(way, text), (name, heading)
        for what in ("Kafka", "Loki"):
            assert what in text[:re.search(way, text).start()], (name, heading, what)


def _logged():
    """Every event name that the code logs, with its levels."""
    events = {}
    for path in [*(REPO / "services").glob("*/src/**/*.py"), *(REPO / "src").rglob("*.py")]:
        for level, event in re.findall(r"\.(critical|error|warning|info)\(\s*f?\"([a-z_]+|\{self\._log_prefix\}[a-z_]+)\"", path.read_text(encoding="utf-8")):
            for prefix in ("orchestrator_crisis", "therapy_crisis", "diagnosis_crisis") if event.startswith("{") else ("",):
                events.setdefault(re.sub(r"^\{.*\}", prefix, event), set()).add(level)
    return events


# CRITICAL, but nobody is missed: the crisis is recorded all the same, only under another id or without the reason
RECORDED = {"safety_crisis_correlation_reused", "escalation_reason_not_encrypted"}


def _missed():
    """Each event that can mean that nobody was told of a crisis, from the places that say so, not from a list of this file."""
    logged = _logged()
    rules = [r for g in yaml.safe_load(_read("infrastructure/grafana/loki/rules/solace.yml"))["groups"] for r in g["rules"]
             if r["labels"].get("path") == "crisis"]
    watched = {pattern for rule in rules for pattern in re.findall(r"event=~?\"([^\"]+)\"", rule["expr"])}
    by_rule = {event for event in logged for pattern in watched if re.fullmatch(pattern, event)}
    step, = re.findall(r"\n6\. After a database outage.*?\n\n", _part("docs/runbooks/alerting.md", "## CrisisEventPublishFailures"), re.S)
    told = [line for line in step.splitlines() if "Nobody was to be paged for it" not in line]  # the figures of analytics (WS-11.F7)
    assert len(step.splitlines()) - len(told) == 1
    by_step = set(re.findall(r"`([a-z_]+)`", "\n".join(told))) & set(logged)
    by_level = {event for event, levels in logged.items()
                if "critical" in levels and re.search(r"crisis|refused_message|escalation|risk", event)} - RECORDED
    assert len(watched) > 10 and len(by_step) > 10 and set(logged) >= RECORDED
    return by_rule | by_step | by_level


def test_the_checklist_searches_the_log_for_a_crisis_that_no_table_shows():
    point = _part("docs/runbooks/backup-restore.md", "### Before the services start again").split("\n**3. ", 1)[1].split("\n**4. ", 1)[0]
    query, = re.findall(r"event=~\"([^\"]+)\"", point)
    missed = _missed()
    assert missed >= {"safety_manual_escalation_failed", "orchestrator_refused_message_not_paged", "chat_refused_messages_left_at_stop",
                      "therapy_crisis_not_kept", "orchestrator_risk_not_reported", "diagnosis_crisis_publish_retry_error"}
    assert sorted(event for event in missed if not re.fullmatch(query, event)) == []
    assert "loki:3100" in point and "docker compose up -d loki grafana" in point
    for event in ("safety_service_stopped", "orchestrator_refused_message_crisis", "login_refused_account_changed"):
        assert not re.fullmatch(query, event), event


def test_a_line_that_names_nobody_reaches_the_clinical_lead_too():
    point = " ".join(_part("docs/runbooks/backup-restore.md", "### Before the services start again").split("\n**3. ", 1)[1].split("\n**4. ", 1)[0].split())
    nobody = re.split(r"line without a `user_id`", point, maxsplit=1)[1]
    assert "(alerting.md#from-a-line-to-a-person)" in nobody and re.search(r"clinical lead the service(,| and) the time", nobody)


def _search():
    """The block that searches Loki in point 3 of the checklist, as an operator pastes it."""
    point = _part("docs/runbooks/backup-restore.md", "### Before the services start again").split("\n**3. ", 1)[1].split("\n**4. ", 1)[0]
    block, = (found for found in re.findall(r"^ *```bash\n(.*?)^ *```$", point, re.M | re.S) if "query_range" in found)
    return block


def _flush():
    """The block of "Finding logs" that has Loki write its lines down before a search by hand."""
    block, = (found for found in re.findall(r"^```bash\n(.*?)^```$", _part("docs/runbooks/alerting.md", "## Finding logs"), re.M | re.S) if "/flush" in found)
    return block


def _asks(block, start, docker, sleep="command sleep $1", timeout=120):
    script = block.replace("<START_OF_THE_OUTAGE>", start)
    assert not re.search(r"<[A-Z_]+>", script)
    return subprocess.run(["bash", "-c", f"docker() {{\n{docker}\n}}\nsleep() {{ {sleep}; }}\n{script}"], stdin=subprocess.DEVNULL,  # noqa: S603, S607
                          capture_output=True, text=True, timeout=timeout, check=False)


def _utc(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def test_the_search_leaves_out_only_lines_that_name_nobody():
    """notification-service writes them every few seconds while Postgres is away: they would bury the others."""
    out = {event for pattern in re.findall(r'event!~"([^"]+)"', _search()) for event in _logged() if re.fullmatch(pattern, event)}
    assert out == {"crisis_page_sweep_failed", "crisis_repage_sweep_failed", "crisis_unacknowledged_count_failed"}
    assert not out & _missed()
    code = _read("services/notification-service/src/domain/crisis_paging.py")
    for event in out:
        assert re.findall(rf'"{event}"(.*)', code) == [", error_type=type(exc).__name__)"], event


class _Loki:
    """The Loki of the compose files: its image, its config and its limits, with a volume that survives a crash."""

    def __init__(self, tmp_path):
        loki = yaml.load(_read("docker-compose.observability.yml"), Loader=_Compose)["services"]["loki"]  # noqa: S506
        limits = loki["deploy"]["resources"]["limits"]
        self.name, self.dir = f"ws04f6-loki-{secrets.token_hex(4)}", tmp_path
        self.curl = f"command docker run --rm -i --network container:{self.name} -v {tmp_path}:/in:ro buildpack-deps:trixie-curl"
        self.begin = (f"docker run -d --name {self.name} --add-host loki:127.0.0.1 --cpus {limits['cpus']} --memory {limits['memory']} -v /loki "
                      f"-v {REPO}/infrastructure/grafana/loki/loki-config.yml:/etc/loki/local-config.yaml:ro {loki['image']} "
                      "-config.file=/etc/loki/local-config.yaml")

    def shell(self, command):
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=180, check=False)  # noqa: S603, S607
        assert done.returncode == 0, (command, done.stderr[-1500:])

    def __enter__(self):
        try:
            self.shell(self.begin)
            self.shell(f"for n in $(seq 90); do {self.curl} curl -fsS http://loki:3100/ready && exit; sleep 1; done; exit 1")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        subprocess.run(["docker", "rm", "-f", "-v", self.name], capture_output=True, timeout=60, check=False)  # noqa: S603, S607

    def push(self, service, lines):
        """In parts that Loki takes: it refuses more than about 4 MB a second, and curl then waits and repeats."""
        for old in self.dir.glob("push-*.json"):
            old.unlink()
        for n in range(0, len(lines), 2500):
            values = [[str(at), json.dumps(line)] for at, line in lines[n:n + 2500]]
            body = {"streams": [{"stream": {"service": service, "container": service}, "values": values}]}
            (self.dir / f"push-{n:06}.json").write_text(json.dumps(body), encoding="utf-8")
        self.shell(f"{self.curl} sh -ec 'for f in /in/push-*.json; do curl -fsS --retry 20 --retry-delay 1 -H \"Content-Type: application/json\" "
                   "--data-binary @$f http://loki:3100/loki/api/v1/push; done'")

    def asks(self, start, block=None):
        """The documented block: `docker compose exec -T grafana curl ...` becomes the same curl beside this Loki."""
        return _asks(block or _search(), start, f'shift 4; {self.curl} "$@"', timeout=600)


def _line(event, user_id, **more):
    """A log line with the fields, and so the size, of one that a retrier of crisis events writes."""
    return {"event_id": str(uuid.uuid4()), "correlation_id": str(uuid.uuid4()), "user_id": user_id, "session_id": str(uuid.uuid4()),
            "error_type": "ConnectionRefusedError", "event": event, "service": "safety-service", "environment": "production",
            "logger": "solace_events.publish_retry", "level": "error", "timestamp": "2026-12-29T10:00:00.123456Z", **more}


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_search_goes_back_to_the_start_of_the_outage(tmp_path):
    """Loki gives a part of the lines and says nothing of the others.

    A shorter time from now shows the same ones again. The oldest one shown is no place to go on from: where an answer goes over a
    full hour, Loki puts older lines of a quiet service into it and leaves out newer ones of a loud one. And a line that is older
    than about 2 hours and 40 minutes, but still in the memory of Loki, is not found at all, as after a longer stop of the stack.
    An answer of about 4000 lines of the real size is over the 4 MB of one message inside Loki, and then no answer comes at all.
    The block is pasted at once after a crash, when Loki still reads its write-ahead log.
    """
    began = int(time.time()) - 4 * 3600
    # an event that must stay in the search although it comes each second and names nobody, and the sweeps
    noise = [((began + n) * 10**9, _line("therapy_crisis_publish_retry_error", "synthetic-many")) for n in range(0, 14300, 2)]
    # two hours, so that at least one full hour of the clock has more than 5000 lines
    noise += [((began + 3600) * 10**9 + n * 8 * 10**8 + 11, _line("safety_crisis_publish_retry_failed", "synthetic-many")) for n in range(9000)]
    assert min(len(json.dumps(line)) for _, line in noise) > 370
    sweeps = [((began + n) * 10**9 + k, {"event": event, "error_type": "ConnectionError"}) for n in range(0, 14300, 15)
              for k, event in enumerate(("crisis_page_sweep_failed", "crisis_repage_sweep_failed", "crisis_unacknowledged_count_failed"))]
    crises = [((began + 60 * n) * 10**9 + 7, _line("safety_manual_escalation_failed", f"synthetic-{n}")) for n in range(1, 5)]
    with _Loki(tmp_path) as loki:
        loki.push("therapy-service", sorted(noise, key=lambda line: line[0]))  # Loki takes no line that is an hour older than the last
        loki.push("notification-service", sweeps)
        loki.push("safety-service", crises)
        loki.shell(f"docker kill {loki.name} && docker start {loki.name}")
        done = loki.asks(_utc(began - 60))
    assert {f"synthetic-{n}" for n in range(1, 5)} <= set(re.findall(r"synthetic-\d", done.stdout)), (done.stderr[-1500:], done.stdout[:300])
    assert len(set(re.findall(r'\["(\d{19})"', done.stdout))) == len(noise) + len(crises)
    assert "_sweep_failed" not in done.stdout and done.stdout.rstrip().endswith("search=complete")


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_loki_that_cannot_write_its_lines_down_is_not_taken_for_a_searched_one(tmp_path):
    """`/flush` answers 204 also when the disk takes nothing, and the old lines are then not found, with a good answer."""
    began = int(time.time()) - 4 * 3600
    with _Loki(tmp_path) as loki:
        loki.push("safety-service", [((began + 60) * 10**9, _line("safety_manual_escalation_failed", "synthetic-1"))])
        loki.shell(f"docker exec -u 0 {loki.name} chmod a-w /loki/chunks")
        refused = loki.asks(_utc(began))
        assert "search=complete" not in refused.stdout and refused.stdout.rstrip().endswith("search=FAILED"), refused.stdout[-500:]
        assert "flush=FAILED" in refused.stdout
        assert "flush=done" not in loki.asks("", _flush()).stdout
        # what the text says to do: make room, restart Loki, repeat the block
        loki.shell(f"docker exec -u 0 {loki.name} chmod u+w /loki/chunks && docker restart {loki.name}")
        assert loki.asks("", _flush()).stdout.rstrip().endswith("flush=done")
        done = loki.asks(_utc(began))
    assert "synthetic-1" in done.stdout and done.stdout.rstrip().endswith("search=complete"), (done.stderr[-1500:], done.stdout[-500:])


FOUND = """echo '{"status":"success","data":{"resultType":"streams","result":[]}}'"""
REFUSED = 'refused "$@"; return'  # as curl: a 503 is an error only for one who gave -f
FLUSHED = r"printf 'loki_ingester_chunks_flush_failures_total 0\nloki_ingester_flush_queue_length 0\n'"


def _loki_says(query, ready=":", flush=":", metrics=FLUSHED):
    """`docker` of the operator, with one shell command for each thing that the block can ask of Loki. It writes down what was asked."""
    return ('case " $* " in *" -f"*) refused() { echo 503; return 22; };; *) refused() { echo 503; };; esac; '
            f'case "$*" in */ready*) echo ready >&2; {ready};; */flush*) echo flush >&2; {flush};; */metrics*) echo metrics >&2; {metrics};; '
            f'*query_range*) echo query >&2; {query};; *) echo "unknown: $*" >&2; return 99;; esac')


def _asked(done):
    return [word for word in done.stderr.split("\n") if word in ("ready", "flush", "metrics", "query")]


@pytest.mark.parametrize("answer", ["", "Ingester not ready: waiting for 15s after being ready", "parse error at line 1, col 9: syntax error"])
def test_a_search_that_got_no_answer_is_not_taken_for_an_empty_one(answer):
    done = _asks(_search(), "2026-12-25T09:30:00Z", _loki_says(f"echo '{answer}'"), sleep=":")
    assert done.stdout.rstrip().endswith("search=FAILED") and "search=complete" not in done.stdout
    assert answer in done.stdout and len(_asked(done)) < 40  # it says why, and does not ask for each minute of a Loki that is down
    empty = _asks(_search(), "2026-12-25T09:30:00Z", _loki_says(FOUND), sleep=":")
    assert empty.stdout.rstrip().endswith("search=complete")


def test_an_answer_that_was_cut_off_on_its_way_is_no_answer():
    done = _asks(_search(), "2026-12-25T09:30:00Z", _loki_says("""echo '{"status":"success","data":{"resu'; return 18"""), sleep=":")
    assert done.stdout.rstrip().endswith("search=FAILED") and "search=complete" not in done.stdout


def test_a_time_with_too_much_for_one_answer_is_asked_in_parts():
    """More than 4 MB, or more than Loki reads in a minute: it gives an empty answer, however often the same question is put."""
    big = r"""for a in "$@"; do case $a in start=*) s=${a#start=};; end=*) e=${a#end=};; esac; done
        if [ $((e - s)) -gt 1800000000000 ]; then echo; else echo "{\"status\":\"success\", \"from\": $s, \"to\": $e}"; fi"""
    done = _asks(_search(), _utc(time.time() - 4 * 3600), _loki_says(big), sleep=":")
    assert done.stdout.rstrip().endswith("search=complete"), done.stdout[-500:]
    parts = [(int(a), int(b)) for a, b in re.findall(r'"from": (\d+), "to": (\d+)', done.stdout)]
    assert len(parts) >= 8 and all(before[1] == after[0] for before, after in zip(parts, parts[1:], strict=False))  # no gap between two parts
    assert parts[-1][1] - parts[0][0] > 4 * 3600 * 10**9 - 10**10


@pytest.mark.parametrize("block, asks, end", [(_search, ["flush", "metrics", "query"], "search=complete"), (_flush, ["flush", "metrics"], "flush=done")])
def test_a_flush_waits_until_loki_has_read_its_write_ahead_log(tmp_path, block, asks, end):
    late = f"echo x >> {tmp_path}/tries; [ $(wc -l < {tmp_path}/tries) -gt 40 ] || {{ {REFUSED}; }}"
    done = _asks(block(), "2026-12-25T09:30:00Z", _loki_says(FOUND, ready=late), sleep=":")
    assert _asked(done) == ["ready"] * 41 + asks and done.stdout.rstrip().endswith(end)


@pytest.mark.parametrize("says", [
    {"ready": REFUSED}, {"flush": REFUSED}, {"metrics": "return 7"}, {"metrics": ":"},
    {"metrics": FLUSHED.replace("total 0", "total 3")}, {"metrics": FLUSHED.replace("length 0", "length 12")}])
def test_a_flush_that_was_not_made_is_not_followed_by_a_search(says):
    done = _asks(_search(), "2026-12-25T09:30:00Z", _loki_says(FOUND, **says), sleep=":")
    assert done.stdout.rstrip().endswith("search=FAILED") and "flush=FAILED" in done.stdout and "query" not in _asked(done)


@pytest.mark.parametrize("says", [{"flush": REFUSED}, {"metrics": "return 7"}, {"metrics": FLUSHED.replace("total 0", "total 3")}])
def test_the_flush_before_a_search_by_hand_says_only_what_was_done(says):
    assert "flush=done" not in _asks(_flush(), "", _loki_says(FOUND, **says), sleep=":").stdout
    assert _asks(_flush(), "", _loki_says(FOUND), sleep=":").stdout.rstrip().endswith("flush=done")


@pytest.mark.parametrize("block", [_search, _flush])
def test_no_command_of_a_pasted_block_reads_the_lines_that_follow_it(block):
    """`exec -T` passes its input on: without this it takes the rest of what the operator pasted, and the shell never sees it."""
    commands = [line for line in block().splitlines() if "docker compose exec" in line]
    assert commands and [line for line in commands if "< /dev/null" not in line] == []


def test_a_start_that_is_no_time_is_not_searched_for():
    done = _asks(_search(), "yesterdayy", _loki_says(FOUND), sleep=":")
    assert done.stdout.rstrip().endswith("search=FAILED") and "search=complete" not in done.stdout and "query" not in _asked(done)


def test_no_runbook_takes_the_newest_lines_for_all_lines():
    for name in DOCS:
        for command in re.findall(r"loki/api/v1/query_range(?:[^\n]|(?<=\\)\n)*", _read(name)):
            assert "limit=1000" in command, (name, command)
        assert not re.search(r"ask again for a shorter time", " ".join(_read(name).split())), name
    assert "http://loki:3100/flush" in _search()
    assert not re.search(r"5000", _part("docs/runbooks/backup-restore.md", "### Before the services start again"))
    said = " ".join(_part("docs/runbooks/alerting.md", "## Finding logs").split())
    for needle in ("does not say", "in parts", "fewer than", "http://loki:3100/ready", "http://loki:3100/flush", "flush=done", "an empty answer", "`start=`", "`end=`", "(backup-restore.md#before-the-services-start-again)"):
        assert needle in said, needle


def test_a_list_with_log_lines_in_front_is_repaired_and_read_back_before_it_replaces_the_only_one(tmp_path):
    choose = _part("docs/runbooks/backup-restore.md", "### Choose the point")
    assert not re.search(r"(last|third) command of the block", " ".join(choose.split()))
    bullet, = re.findall(r"^- \*\*Look into a file.*?(?=^- )", choose, re.M | re.S)
    repair, = re.findall(r"^ *```bash\n(.*?)^ *```$", bullet, re.M | re.S)
    assert "mv " not in repair and "`mv /etc/solace/restore-list-new.json /etc/solace/restore-list.json`" in " ".join(bullet.split())
    for case, there, read in (("log lines", "#1 building\n#2 DONE\n" + SAYS, SAYS), ("no list", "#1 building\n", None)):
        home = tmp_path / case.replace(" ", "-")
        (home / "etc").mkdir(parents=True)
        (home / "etc/restore-list.json").write_text(there, encoding="utf-8")
        done = _operator(home, repair, """case "$*" in *"scripts.restore_list --compare -") echo "READ BACK:"; cat;; esac""")
        assert done.stdout == (f"READ BACK:\n{read}" if read else ""), (case, done.stderr)
        assert (home / "etc/restore-list.json").read_text(encoding="utf-8") == there, case
        assert (home / "etc/restore-list-new.json").stat().st_mode & 0o077 == 0, case


def _list_blocks():
    return [(name, block) for name in ("docs/runbooks/backup-restore.md", "docs/runbooks/deploy.md")
            for block in re.findall(r"^ *```bash\n(.*?)^ *```$", _read(name), re.M | re.S) if "scripts.restore_list --since" in block]


def _loads(path):
    """What the real reader of the list says about a file."""
    code = "import sys; from scripts.restore_list import load_list; load_list(sys.argv[1])"
    service = REPO / "services/user-service"
    env = {"PATH": os.environ["PATH"], "ENVIRONMENT": "test",
           "PYTHONPATH": os.pathsep.join(map(str, (service, REPO, REPO / "src")))}
    done = subprocess.run([sys.executable, "-c", code, str(path)], cwd=service, env=env, capture_output=True, text=True,  # noqa: S603
                          timeout=120, check=False)
    return done.returncode == 0, done.stderr[-300:]


@pytest.mark.integration
@pytest.mark.realinfra
def test_every_block_that_writes_the_list_writes_one_that_can_be_read(host, tmp_path):
    blocks = _list_blocks()
    assert len(blocks) == 4     # before a restore, before a second one, at a rollback, and when Postgres does not start
    # everything but `run` needs the stack
    only_run = 'docker() { case "$2" in run) command docker "$@";; esac; }\ngrep() { :; }\n'
    for number, (name, block) in enumerate(blocks):
        etc = tmp_path / f"etc-{number}"
        etc.mkdir()
        if "--also" in block:
            (etc / "restore-list.json").write_text(SAYS, encoding="utf-8")
        script = re.sub(r"<[A-Z_]+>", "2026-12-25T09:30:00Z", re.sub(r"(?m)^ *export SOLACE_IMAGE_TAG=.*$", "", block))
        done = host.bash(only_run + script.replace("cd /opt/solace", f"cd {REPO}").replace("/etc/solace", str(etc)))
        path = etc / "restore-list.json"
        assert path.is_file(), (name, done.stderr[-1500:])
        assert _loads(path) == (True, ""), (name, path.read_text(encoding="utf-8")[:200])


def _operator(home, block, docker):
    """Run a block with another ``docker``, and with the two directories of the host in ``home``."""
    for one in ("etc", "opt"):
        (home / one).mkdir(parents=True, exist_ok=True)
    script = re.sub(r"<[A-Z_]+>", "2026-12-25T09:30:00Z", block).replace("/etc/solace", f"{home}/etc").replace("/opt/solace", f"{home}/opt")
    return subprocess.run(["bash", "-c", f"docker() {{\n{docker}\n}}\n{script}"], stdin=subprocess.DEVNULL, capture_output=True, text=True,  # noqa: S603, S607
                          timeout=60, check=False)


def test_a_list_that_was_not_written_now_is_never_read_back(tmp_path):
    """The list of an older incident is a good list too: read back after a refused write, it looks like the one of today."""
    blocks = _list_blocks()
    assert len(blocks) == 4
    for number, (name, block) in enumerate(blocks):
        for case, there in (("an older list", "older"), ("no list", None)):
            home = tmp_path / f"{number}-{there}"
            (home / "etc").mkdir(parents=True)
            path = home / "etc/restore-list.json"
            if there:
                path.write_text(there, encoding="utf-8")
            done = _operator(home, block, """case "$*" in *--since*) return 1;; *--compare*) echo "READ BACK: $(cat)";; esac""")
            assert "READ BACK" not in done.stdout, (name, case)
            assert (path.read_text(encoding="utf-8") if path.exists() else None) == there, (name, case)
        good = tmp_path / f"{number}-good"
        (good / "etc").mkdir(parents=True)
        if "--also" in block:
            (good / "etc/restore-list.json").write_text("older", encoding="utf-8")
        done = _operator(good, block, """case "$*" in *--since*) echo new;; *--compare*) echo "READ BACK: $(cat)"; return 4;; esac""")
        assert "READ BACK: new" in done.stdout and (good / "etc/restore-list.json").read_text(encoding="utf-8") == "new\n", (name, done.stderr)


@pytest.mark.parametrize(("name", "heading"), [
    ("docs/runbooks/deploy.md", "## Rollback"), ("docs/runbooks/deploy.md", "### When the new release keeps Postgres from starting"),
    ("docs/runbooks/backup-restore.md", "### Choose the point")])
def test_the_operator_goes_on_only_with_a_list_of_now(name, heading):
    text = " ".join(_part(name, heading).split())
    assert re.search(r"[Gg]o on only when[^.]*`written: \.\.\.`[^.]*`was written at`[^.]*now", text)
    assert "`cannot overwrite existing file`" in text and re.search(r"older, closed incident[^.]*away", text)
    code = _read("scripts/restore_list.py")
    assert 'f"written: {_count(listed)}"' in code and "and was written at" in code


@pytest.mark.integration
@pytest.mark.realinfra
def test_every_documented_run_prints_only_what_its_program_says(host):
    runs = {re.sub(r"<[A-Z_]+>", "2026-12-25T09:30:00Z", re.sub(r" #.*", "", run)).strip()
            for name in DOCS for run in _runs(name) if " -p " not in run}
    assert len(runs) > 12
    for run in sorted(runs):
        run = run.replace("docker compose run", "docker compose run --no-deps", 1)      # the database is not here
        done = host.bash(run)
        assert (done.returncode, done.stdout) == (0, SAYS), (run, done.stderr[-1500:], done.stdout[:200])


# --- Ctrl-C and `exec -T` (HUNT-runbook-commands-as-typed-2) ----------------------------------------------------------


ONBOARDING = "docs/runbooks/clinician-onboarding.md"


@pytest.mark.integration
@pytest.mark.realinfra
def test_ctrl_c_ends_only_the_client_of_an_exec(tmp_path):
    """The reason for what the runbook says: the command in the container goes on, and what it prints is lost."""
    name = f"ws04f6-{secrets.token_hex(4)}"
    (tmp_path / "compose.yml").write_text(json.dumps({"services": {"a": {
        "image": DUMMY_IMAGE, "network_mode": "none", "stop_grace_period": "1s", "entrypoint": ["sleep", "600"]}}}), encoding="utf-8")
    compose = ["docker", "compose", "-p", name, "-f", str(tmp_path / "compose.yml")]

    def run(*command):
        return subprocess.run([*compose, *command], env=_scrubbed_env(), capture_output=True, text=True, timeout=120, check=False)  # noqa: S603

    try:
        started = run("up", "-d", "--wait")
        assert started.returncode == 0, started.stderr[-1500:]
        script = "trap 'echo interrupted > /tmp/end; exit 1' INT; touch /tmp/began; sleep 4; echo finished > /tmp/end; echo result=done"
        client = subprocess.Popen([*compose, "exec", "-T", "a", "sh", "-c", script], env=_scrubbed_env(), text=True,  # noqa: S603
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        for _ in range(60):
            if run("exec", "-T", "a", "test", "-e", "/tmp/began").returncode == 0:
                break
        os.killpg(client.pid, signal.SIGINT)      # what the terminal sends for Ctrl-C
        out, _ = client.communicate(timeout=60)
        assert client.returncode != 0 and "result=" not in out
        for _ in range(60):
            if (end := run("exec", "-T", "a", "cat", "/tmp/end")).returncode == 0:
                break
            time.sleep(0.5)
        assert end.stdout == "finished\n"
    finally:
        run("down", "-v", "--remove-orphans")


def test_the_onboarding_runbook_does_not_promise_that_ctrl_c_stops_anything():
    text = _read(ONBOARDING)
    commands = re.findall(r"docker compose exec [^\n]*(?:\\\n[^\n]*)*", text)
    assert len(commands) > 6 and all(" -T " in command for command in commands)
    flat = " ".join(text.split())
    assert "Ctrl-C removes" not in flat and "still finishes and says so" not in flat
    interrupted = " ".join(_part(ONBOARDING, "### An interrupted run").split())
    assert "Ctrl-C does not stop" in interrupted and "goes on in the container" in interrupted and "on-call list" in interrupted
    reset = " ".join(_part(ONBOARDING, "### A lost second factor").split())
    after = reset.split("Ctrl-C does not stop", 1)[1]
    # it cannot be called back, so the look comes before --confirm, and a dry run shows afterwards how far it came
    assert "cannot be called back" in reset and "without `--confirm`" in after and "`second_factor`" in after


# --- who is a primary and who is a backup (HUNT-runbook-commands-as-typed-4) -------------------------------------------


def test_both_runbooks_have_the_operator_look_for_a_primary_and_a_backup():
    onboarding = " ".join(_part(ONBOARDING, "## 3. On-call, backup and patients").split())
    restore = " ".join(_part("docs/runbooks/backup-restore.md", "### Before the services start again")
                       .split("\n**7. ", 1)[1].split("\n**8. ", 1)[0].split())
    for text in (onboarding, restore):
        assert re.search(r"at least one with `\"backup\": false` and one with `\"backup\": true`", text)


# --- what the secrets runbook says of the guards and of the audit key (AUD-WS-04-3, AUD-H5-4, AUD-WS-09-6) --------------


def test_the_secrets_runbook_says_what_strict_refuses_and_how_long_a_secret_made_by_hand_is():
    from solace_security.production_guards import MIN_SECRET_BITS, MIN_SECRET_ENTROPY_BITS_PER_CHAR

    assert (MIN_SECRET_BITS, MIN_SECRET_ENTROPY_BITS_PER_CHAR) == (112, 3.0)      # other floors need another length in the text
    head = " ".join(_read("docs/runbooks/secrets.md").split("\n## Change a secret on a running stack", 1)[0].split())
    for needle in ("in every secret file", "weak", "not from a file", "32 random characters", "python -c 'import secrets; print(secrets.token_urlsafe(32))'"):
        assert needle in head, needle


def test_a_forgotten_audit_key_is_said_to_page():
    part = " ".join(_part("docs/runbooks/secrets.md", "### Rotate the audit key").split())
    said = part.split("**If the retired list is forgotten**", 1)[1].split("**When an old key", 1)[0]
    assert "no alert" not in said and "(alerting.md#auditchainverifyfailed)" in said and "30 minutes" in said
    assert "after every rotation" in said       # the command is faster than the alert
    rule, = (r for g in yaml.safe_load(_read("infrastructure/prometheus/rules/solace.yml"))["groups"] for r in g["rules"]
             if r.get("alert") == "AuditChainVerifyFailed")
    assert rule["for"] == "30m"
