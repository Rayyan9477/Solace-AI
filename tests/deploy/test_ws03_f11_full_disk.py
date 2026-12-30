"""WS-03.F11: a full data volume on the one host. Prevent it (every store beside Postgres has a cap, and the caps fit), keep
room to act (a reserve file), tell somebody (alarms that do not live on that disk), and find the way back (one block of the
runbook, run here on a small volume that is filled on purpose)."""
import json
import re
import secrets
import subprocess
import textwrap
import time

import pytest

from deploy.env.registry import APP_SERVICES
from solace_events.config import TOPIC_CONFIGS, SolaceTopic
from tests.deploy.conftest import REPO, _scrubbed_env
from tests.deploy.test_mvp_043_cfn_template import _alarms, _dimensions, _user_data, _written_file
from tests.deploy.test_mvp_352_deploy_runbook import DUMMY_IMAGE

ALERTING = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
DEPLOY_RUNBOOK = (REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8")
HOST_SCRIPT = (REPO / "deploy/host/solace-host.sh").read_text(encoding="utf-8")
FRAGMENTS = ("docker-compose.observability.yml", "docker-compose.backup.yml")
RESERVE = "/var/lib/docker/solace-reserve"
MB, GB = 2**20, 2**30


def _bytes(text):
    number, unit = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMG]?)i?B?", str(text), re.I).groups()
    return int(float(number) * {"": 1, "K": 2**10, "M": MB, "G": GB}[unit.upper()])


def _section(text, heading):
    level = heading.split(" ", 1)[0]
    return re.split(rf"\n#{{2,{len(level)}}} ", text.split(f"\n{heading}\n", 1)[1], maxsplit=1)[0]


def _blocks(text):
    return [textwrap.dedent(b) for b in re.findall(r"^ *```bash\n(.*?)^ *```$", text, re.M | re.S)]


@pytest.fixture
def strict(render):
    return render("strict", fragments=FRAGMENTS)


# --- prevent: every store beside Postgres has a cap, and together they fit -------------------------------------------------


def _prometheus(strict):
    flags = dict(flag.lstrip("-").split("=", 1) for flag in strict.services["prometheus"]["command"] if "=" in flag)
    # with a size alone Prometheus forgets its 15 days and keeps everything up to the size
    assert flags["storage.tsdb.retention.time"] == "15d"
    # it counts the write-ahead log, and deletes whole blocks only when it makes a new one: every two hours
    return _bytes(flags["storage.tsdb.retention.size"]) + GB // 2


def _loki(strict):
    # what is written in the two hours until a chunk that is due is deleted (test_ws03_f11_loki_size.py)
    return int(strict.services["loki"]["environment"]["LOKI_KEEP_MB"]) * MB + GB // 2


def _kafka(_strict):
    capped = [c for c in TOPIC_CONFIGS.values() if c.retention_bytes is not None]
    # those of the crises and the erasures keep all of their seven days: small events, few of them. Nothing writes to the audit topic
    return sum(c.partitions * (c.retention_bytes + c.segment_bytes) for c in capped) + GB


def _redis(strict):
    # the append-only file is written anew when it has doubled, beside the old one
    return 3 * int(strict.services["redis"]["deploy"]["resources"]["limits"]["memory"])


def _zookeeper(strict):
    environment = strict.services["zookeeper"]["environment"]
    # without this it keeps every snapshot and every log for ever
    assert int(environment["ZOOKEEPER_AUTOPURGE_PURGE_INTERVAL"]) == 24
    assert int(environment["ZOOKEEPER_AUTOPURGE_SNAP_RETAIN_COUNT"]) == 3
    return GB // 2


#: what each named volume can hold at most. A new volume needs a cap and a line here
STORES = {
    "prometheus_data": _prometheus, "loki_data": _loki, "kafka_data": _kafka, "redis_data": _redis,
    "zookeeper_data": _zookeeper, "zookeeper_logs": _zookeeper,
    # settings, certificates, positions, silences and text files
    **dict.fromkeys(("grafana_data", "caddy_data", "caddy_config", "alertmanager_data", "alloy_data", "docker_proxy_sock",
                     "solace_textfile_metrics"), lambda _: 100 * MB)}
#: the database, its log on the way to the backup, and what a backup or a restore unpacks
OF_POSTGRES = {"postgres_data", "pg_wal_spool", "pg_backup_work", "pg_wal_restore"}
ROOM_OF_POSTGRES = 20 * GB
#: measured in December 2026 with `docker system df -v`: 1.4 GB for the eleven images of a release, 4.3 GB for the others
RELEASE, OTHER_IMAGES = 3 * GB, 6 * GB
#: Kafka and ZooKeeper write 10 files of 100 MB each about their garbage collection into their containers
GC_LOGS = 2 * GB


def _container_logs(strict):
    total = 0
    for name, service in strict.services.items():
        logs = service.get("logging") or {}
        assert logs.get("driver") == "json-file" and {"max-size", "max-file"} <= set(logs.get("options") or {}), name
        total += _bytes(logs["options"]["max-size"]) * int(logs["options"]["max-file"])
    return total


def _build_cache(cfn_template):
    [rule] = json.loads(_written_file(cfn_template, "/etc/docker/daemon.json"))["builder"]["gc"]["policy"]
    assert rule["all"] is True
    return _bytes(rule["keepStorage"])


def _reserve():
    size, = re.findall(rf"fallocate -l (\S+) {RESERVE}", HOST_SCRIPT)
    return _bytes(size)


def test_the_caps_of_all_stores_fit_the_data_volume_with_room_for_postgres(strict, cfn_template):
    volumes = {m["source"] for s in strict.services.values() for m in s.get("volumes") or [] if m["type"] == "volume"}
    named = {name for name in volumes if name in strict.config["volumes"]}
    assert volumes == named, "a volume without a name is a store that nobody sees"
    assert named - OF_POSTGRES == set(STORES), "a new store needs a cap"
    caps = {name: cap(strict) for name, cap in STORES.items()} | {
        "container logs": _container_logs(strict), "images": 2 * RELEASE + OTHER_IMAGES, "gc logs": GC_LOGS,
        "build cache": _build_cache(cfn_template), "reserve": _reserve()}
    size = cfn_template["Parameters"]["DataVolumeSizeGb"]
    # at the smallest size that the template takes, and below the first alarm
    total = sum(caps.values()) + ROOM_OF_POSTGRES
    assert total <= 0.8 * min(size["MinValue"], size["Default"]) * GB, {k: round(v / GB, 1) for k, v in caps.items()}


def test_the_crises_and_the_erasures_have_no_cap_on_their_size():
    """A cap deletes what is oldest, also when nobody has read it yet."""
    without = {topic for topic, config in TOPIC_CONFIGS.items() if config.retention_bytes is None}
    assert without == {SolaceTopic.SAFETY, SolaceTopic.USERS, SolaceTopic.AUDIT}


@pytest.mark.parametrize("text", [
    next(line for line in _section(ALERTING, "## HostDiskUsage").splitlines() if line.startswith("2. ")),
    _section((REPO / "docs/KNOWN-LIMITATIONS.md").read_text(encoding="utf-8"), "### 4.7 Everything of the host is on one disk")],
    ids=["runbook", "limitations"])
def test_the_texts_name_what_has_no_cap(text):
    """Who reads that Kafka has a cap looks only at Postgres while the topic of the crises fills the disk."""
    for topic, config in TOPIC_CONFIGS.items():
        assert (f"`{config.name}`" in text) == (config.retention_bytes is None), topic
    text = " ".join(text.split())
    assert "from before this release" in text and "7 days" in text and "Every store beside Postgres has a cap" not in text
    # and which of them never expires: somebody who sizes the disk must not count on its age
    for config in TOPIC_CONFIGS.values():
        assert bool(re.search(rf"`{re.escape(config.name)}` has no limit of age either, and nothing is written to it", text)) == (config.retention_ms < 0)


def test_the_runbook_looks_at_kafka_too_and_deletes_nothing_from_it():
    host = _section(ALERTING, "## HostDiskUsage").split("\n### ")[0]
    second = next(line for line in host.splitlines() if line.startswith("2. "))
    assert "`kafka_data`" in second and "/var/lib/kafka/data" in second
    never = next(line for line in host.splitlines() if line.startswith("**Never** run"))
    assert "Kafka" in never and "`solace.safety`" in never


def test_the_docker_of_the_host_has_its_caps_before_it_starts(cfn_template):
    settings = json.loads(_written_file(cfn_template, "/etc/docker/daemon.json"))
    assert settings["log-driver"] == "json-file" and settings["log-opts"] == {"max-size": "10m", "max-file": "3"}
    script = _user_data(cfn_template)
    assert script.index("/etc/docker/daemon.json") < script.index("systemctl enable --now docker")


OLD_IMAGES = """solace/user-service:r3
solace/user-service:r2
solace/user-service:r1
solace/pg-backup:r1
solace/pg-backup:dev
solace/safety-service:<none>
solace/sops-tools:latest
"""


def _image_block():
    block, = (b for b in _blocks(_section(DEPLOY_RUNBOOK, "## Upgrade")) if "docker rmi" in b)
    return block


def test_an_upgrade_removes_the_images_of_all_releases_but_two():
    """`docker image prune` alone never removes an image that has a tag, and every release has its own."""
    block = _image_block().replace("<NEW_TAG>", "r3").replace("<PREVIOUS_TAG>", "r2")
    fake = f"""cd() {{ :; }}
docker() {{ case "$1 $2" in "image ls") printf '%s' '{OLD_IMAGES}' ;; *) echo "docker $*" ;; esac; }}
"""
    out = subprocess.run(["bash", "-c", fake + block], capture_output=True, text=True, timeout=30, check=False)  # noqa: S603, S607
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == ["docker rmi solace/user-service:r1", "docker rmi solace/pg-backup:r1",
                                       "docker rmi solace/pg-backup:dev", "docker image prune -f"]
    # with a tag that somebody forgot to fill in it removes nothing
    for text in (block.replace("r2", "", 1), block.replace("r3", "", 1)):
        out = subprocess.run(["bash", "-c", fake + text], capture_output=True, text=True, timeout=30, check=False)  # noqa: S603, S607
        assert out.returncode != 0 and "docker rmi" not in out.stdout, text


# --- tell: from outside the stack, and more than once -----------------------------------------------------------------------


def test_the_data_volume_mails_again_at_90_and_at_95_percent(cfn_template):
    """An alarm mails when it changes its state, so one alarm at 80 percent mails once and is then silent up to the end."""
    alarms = {a["Threshold"]: a for a in _alarms(cfn_template) if _dimensions(a).get("path") == "/var/lib/docker"}
    assert sorted(alarms) == [80, 90, 95]
    for threshold, alarm in alarms.items():
        assert alarm["ComparisonOperator"] == "GreaterThanThreshold" and alarm["AlarmActions"] == [{"Ref": "AlarmTopic"}]
        assert alarm["TreatMissingData"] == "breaching", threshold     # not blind when the agent dies
        assert "alerting.md" in alarm["AlarmDescription"] and f"{threshold} percent" in alarm["AlarmDescription"]
    assert alarms[95]["Period"] * alarms[95]["EvaluationPeriods"] <= 300


def test_the_runbook_says_that_prometheus_is_blind_on_a_full_disk():
    blind, = (line for line in _section(ALERTING, "## What alerting cannot see").splitlines() if "full disk" in line)
    for needle in ("`/-/healthy`", "`RESOLVED`", "empty answer", "(#hostdiskusage)"):
        assert needle in blind, needle
    host = _section(ALERTING, "## HostDiskUsage")
    assert re.search(r"RESOLVED`? mail[^.]*worth nothing", host) and "CloudWatch" in host and "90" in host and "95" in host
    empty, = (line for line in _section(ALERTING, "### Is it still happening").splitlines() if line.startswith("- **An empty answer**"))
    assert "full" in empty and "(#hostdiskusage)" in empty
    # what to read in place of the metrics, straight from the containers
    for event in ("safety_crisis_record_failed", "orchestrator_crisis_event_publish_failed", "therapy_crisis_event_publish_failed",
                  "diagnosis_crisis_event_publish_failed"):
        assert event in host, event
    assert "docker compose logs" in host


# --- what runs: the list of Docker can be wrong after a full disk ------------------------------------------------------------


def test_no_check_relies_on_the_list_of_docker():
    """After a full disk `docker compose ps` calls a container healthy that has ended, and `up -d` does not start it."""
    asks = _section(ALERTING, "### Does it really run")
    assert "docker inspect" in _blocks(asks)[0] and "`up -d`" in asks and "Up (healthy)" in asks
    # one that has ended says `exited`; without an answer nobody knows, so nothing is restarted on that
    assert "no state" in asks and "`exited`" in asks
    # what was never created is neither: there Docker did answer, and asking again helps nobody
    assert "`no container`" in asks and "(#after-a-full-disk)" in asks
    # of any service: also the one that pages can be dead and listed as healthy
    lines = [line for line in ALERTING.replace(asks, "").splitlines() if re.search(r"docker compose ps(?! -a -q)", line)]
    assert len(lines) >= 10 and [line[:90] for line in lines if "(#does-it-really-run)" not in line and line != "docker compose ps alertmanager"] == []
    assert "(#does-it-really-run)" in _section(ALERTING, "## Set up")      # the block with that one command
    for alert, checks in {"CrisisOutboxBacklog": 1, "CrisisConsumerStalled": 1, "CrisisEventPublishFailures": 2, "ServiceNotReady": 1,
                          "RateLimitBackendErrors": 1, "LogPipelineDown": 1, "ErasureRepeatFailing": 1, "AuditWriteFailures": 1,
                          "NotificationConsumerLag": 1, "ContainerUnhealthy": 2, "MemoryWritesFailing": 1, "NodeExporterDown": 1,
                          "BackupStale": 1, "solace-staging-watch-alert-path": 1}.items():
        assert _section(ALERTING, f"## {alert}").count("(#does-it-really-run)") == checks, alert
    assert "(alerting.md#does-it-really-run)" in (REPO / "docs/runbooks/backup-restore.md").read_text(encoding="utf-8")


NOT_ALL_THERE = r"""cd() { :; }
docker() { case "$*" in
    "compose ps -a -q postgres") ;;
    "compose ps -a -q kafka") echo "Cannot connect to the Docker daemon" >&2; return 1 ;;
    "compose ps -a -q "*) echo "id-${!#}" ;;
    "inspect "*id-loki) echo; echo "Error: No such object" >&2; return 1 ;;
    "inspect "*id-*) echo "running " ;;
    *) echo "docker inspect requires at least 1 argument" >&2; return 1 ;;
esac; }
"""


@pytest.mark.parametrize("text", [_section(ALERTING, "### Does it really run"), _section(DEPLOY_RUNBOOK, "## Stop the services in order")],
                         ids=["alerting", "deploy"])
def test_the_check_tells_a_service_without_a_container_from_a_docker_without_an_answer(text):
    out = subprocess.run(["bash", "-c", NOT_ALL_THERE + _blocks(text)[0]], capture_output=True, text=True, timeout=30, check=False)  # noqa: S603, S607
    lines = [line.strip() for line in out.stdout.splitlines()]
    assert "postgres no container" in lines and {"kafka", "loki"} <= set(lines), lines
    assert "`no container`" in text


GATE = "docker inspect"


def test_the_stop_in_order_looks_at_what_really_runs():
    """A dead database that reads `healthy` lets the services go that hold unsent crises, and they lose them."""
    first = _blocks(_section(DEPLOY_RUNBOOK, "## Stop the services in order"))[0]
    assert GATE in first and "docker compose ps postgres kafka loki alloy" not in first
    fake = """cd() { :; }
docker() { case "$*" in
    "compose ps -a -q "*) echo "id-${!#}" ;;
    "inspect "*id-postgres) echo "exited healthy" ;;
    "inspect "*id-loki | "inspect "*id-alloy) echo "running " ;;
    "inspect "*) echo "running healthy" ;;
esac; }
"""
    out = subprocess.run(["bash", "-c", fake + first], capture_output=True, text=True, timeout=30, check=False)  # noqa: S603, S607
    assert [line.split() for line in out.stdout.splitlines()] == [
        ["postgres", "exited", "healthy"], ["kafka", "running", "healthy"], ["loki", "running"], ["alloy", "running"]], out.stderr


# --- the way back -------------------------------------------------------------------------------------------------------------


def _way_back():
    block, = (b for b in _blocks(_section(ALERTING, "### After a full disk")) if "docker compose restart" in b)
    return block


def test_the_way_back_deletes_the_reserve_first_and_never_uses_up():
    lines = [line for line in _way_back().splitlines() if line.strip()]
    assert lines[:2] == ["cd /opt/solace", f"rm -f {RESERVE}"]
    assert " up " not in _way_back()
    section = _section(ALERTING, "### After a full disk")
    assert section.index("docker compose restart") < section.index("fallocate -l")       # and it is made again at the end
    assert f"fallocate -l 2G {RESERVE}" in section and "(#crisiseventpublishfailures)" in section
    for name in ("safety-service", "orchestrator-service", "therapy-service", "diagnosis-service"):
        assert name in section, name


# Each writes to the one volume, as the stores of the stack do, and ends when that is full
WRITES = "trap 'exit 0' TERM; while true; do echo line >>/vol/$$HOSTNAME && dd if=/dev/zero of=/vol/$$HOSTNAME.new bs=16k count=1 2>/dev/null && mv /vol/$$HOSTNAME.new /vol/$$HOSTNAME || exit 1; sleep 0.3; done"
HOLDS = "trap 'exit 0' TERM; while true; do sleep 0.2; done"
STORES_THAT_STOP = ("postgres", "redis", "zookeeper", "kafka")


class _SmallVolume:
    """The services of the stack by name, on one volume of 16 MB in memory."""

    def __init__(self, strict, tmp_path):
        self.name, self.dir = f"ws03f11-{secrets.token_hex(4)}", tmp_path
        self.names = list(strict.services)
        services = {}
        for name in self.names:
            stops = name in STORES_THAT_STOP
            services[name] = {
                "image": DUMMY_IMAGE, "network_mode": "none", "stop_grace_period": "5s", "volumes": ["vol:/vol"], "hostname": name,
                "entrypoint": ["/bin/sh", "-c", "exit 0" if name == "migrate" else WRITES if stops else HOLDS],
                # as the restart policy that gave up: the shared Docker of this machine still has room to start them
                "restart": "no", "healthcheck": {"test": ["CMD", "true"], "interval": "1s", "start_period": "0s"}}
        (tmp_path / "small.json").write_text(json.dumps({"name": self.name, "services": services, "volumes": {
            "vol": {"driver": "local", "driver_opts": {"type": "tmpfs", "device": "tmpfs", "o": "size=16m,mode=1777"}}}}), encoding="utf-8")
        self.env = _scrubbed_env() | {"COMPOSE_FILE": str(tmp_path / "small.json"), "COMPOSE_PROJECT_NAME": self.name}

    def bash(self, script, check=True):
        out = subprocess.run(["bash", "-c", script], env=self.env, cwd=self.dir, stdin=subprocess.DEVNULL,  # noqa: S603, S607
                             capture_output=True, text=True, timeout=600, check=False)
        assert not check or out.returncode == 0, out.stderr[-2000:]
        return out.stdout

    def states(self):
        """``{service: (what Docker really knows, when it started)}``"""
        ids = self.bash("docker compose ps -a -q").split()
        shown = self.bash("docker inspect --format '{{index .Config.Labels \"com.docker.compose.service\"}} {{.State.Status}} "
                          "{{.State.StartedAt}}' " + " ".join(ids))
        return {name: (state, at) for name, state, at in (line.split() for line in shown.splitlines())}


@pytest.fixture
def small(strict, tmp_path):
    stack = _SmallVolume(strict, tmp_path)
    try:
        stack.bash("docker compose up -d")
        yield stack
    finally:
        stack.bash("docker compose down -v --timeout 1", check=False)
        assert stack.bash(f"docker ps -aq --filter label=com.docker.compose.project={stack.name}") == ""


# What Docker showed on a full disk (the probes of the finding): the list and `up` still believe what was written down last.
STALE = """
docker() { case "$*" in
    "compose ps" | "compose ps -a" | "compose ps "[a-z]*) echo "NAME STATUS"; echo "all Up 3 minutes (healthy)" ;;
    "compose up "*) echo "Container Running" ;;
    *) command docker "$@" ;;
esac; }
cd() { :; }
sleep() { command sleep 0.5; }
"""


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_way_back_starts_what_a_full_volume_has_stopped_and_nothing_else(small):
    small.bash("docker compose exec -T loki dd if=/dev/zero of=/vol/solace-reserve bs=1M count=4 2>/dev/null")
    end = time.monotonic() + 60
    while {small.states()[name][0] for name in STORES_THAT_STOP} != {"exited"}:
        assert time.monotonic() < end, small.states()
        # until it is full, and again: a store that replaces a file at that moment frees the blocks of the old one
        small.bash("docker compose exec -T loki sh -c 'cat /dev/zero >>/vol/eaten'", check=False)
    before = small.states()
    # one of the services was on its way down as well, and autoheal is stopped while this goes on
    small.bash("docker compose kill analytics-service")
    block = _way_back().replace(f"rm -f {RESERVE}", "docker compose exec -T loki rm -f /vol/solace-reserve")
    block = block.replace("df -h /var/lib/docker", "docker compose exec -T loki df -h /vol")
    shown = small.bash(STALE + block)
    after = small.states()
    assert {name: state for name, (state, _) in after.items() if state != "running"} == {"migrate": "exited"}, shown
    started = {name for name in after if after[name][1] != before[name][1]}
    assert started == {*STORES_THAT_STOP, "analytics-service", "autoheal"}, shown
    # the database and the broker before everything that needs them, and nothing that holds a crisis in memory was touched
    order = sorted(started, key=lambda name: after[name][1])
    assert order[:4] == list(STORES_THAT_STOP) and "safety-service" not in started
    said = re.findall(r"^(\S+) does not run", shown, re.M)
    assert said == order, shown
    assert set(APP_SERVICES) <= {line.split()[0] for line in shown.splitlines() if line.strip()}      # the list at the end


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_way_back_and_the_real_docker_agree_on_what_is_missing(small):
    """One service without a container, and one container that Docker does not find: the stand-in below says the same."""
    small.bash("docker compose rm -sf notification-service")
    before = small.states()
    lost = """docker() { case "$*" in "compose ps -a -q safety-service") echo ws03f11-no-such-container ;; *) command docker "$@" ;; esac; }
cd() { :; }
rm() { :; }
"""
    shown = small.bash(lost + _way_back().replace("df -h /var/lib/docker", ":")).splitlines()
    assert "notification-service no container" in shown and "safety-service no answer" in shown, shown
    assert "safety-service: Docker says 'no answer'. LEFT ALONE, it may still run" in shown, shown
    # and the command of the runbook creates that one, and touches no other
    small.bash(CREATE.replace("<service>", "notification-service"))
    after = small.states()
    assert after.pop("notification-service")[0] == "running"
    del before["autoheal"], after["autoheal"]
    assert after == before


FAKE_DOCKER = r"""cd() { :; }
rm() { :; }
df() { :; }
sleep() { echo "sleep $1"; }
next() {     # the first line of a file, which goes unless it is the last one
  head -n 1 "$1"
  [ "$(wc -l <"$1")" = 1 ] || sed -i 1d "$1"
}
docker() { case "$*" in
    "compose config --services") printf '%s\n' $ALL ;;
    "compose ps -a -q "*) case "$(next "$DIR/${!#}.id")" in there) echo "id-${!#}" ;; never) ;; *) return 1 ;; esac ;;
    "inspect --format "*" id-"*) SAID=$(next "$DIR/${!##id-}.state")      # the real one prints an empty line before it fails
        if [ "$SAID" = error ]; then echo; return 1; fi; echo "$SAID" ;;
    "inspect "*) echo '"docker inspect" requires at least 1 argument' >&2; return 1 ;;
    "compose restart "*) echo "restarted ${!#}"; [ ! -f "$DIR/${!#}.after" ] || command mv "$DIR/${!#}.after" "$DIR/${!#}.state" ;;
    "compose stop autoheal") ;;
    *) echo "unexpected: docker $*" ;;
esac; }
"""


def _walk(tmp_path, states, *, after=None, ids=None):
    """What the block says when Docker answers ``states`` (one after the other, the last one for ever; ``error``: no answer).

    ``ids``: what it says to the question for the container: ``there``, ``never`` (it has none) or ``error``."""
    for kind, answers in (("state", states), ("after", after or {}), ("id", {name: ["there"] for name in states} | (ids or {}))):
        for name, lines in answers.items():
            (tmp_path / f"{name}.{kind}").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    out = subprocess.run(["bash", "-c", FAKE_DOCKER + _way_back()], capture_output=True, text=True, timeout=120, check=False,  # noqa: S603, S607
                         env=_scrubbed_env() | {"DIR": str(tmp_path), "ALL": " ".join(states)})
    assert "unexpected" not in out.stdout, out.stdout
    return out.stdout.splitlines()


#: those of the stack that the block starts first, and one of the four that hold a crisis in memory
FIRST = ("postgres", "redis", "zookeeper", "kafka", "user-service", "notification-service", "loki", "alloy")
UP, DOWN = ["running healthy"], ["exited healthy"]


def _stack(**changed):
    return dict.fromkeys(["alloy", "analytics-service", *FIRST[:-1], "safety-service"], UP) | {
        "migrate": ["exited "]} | {name.replace("_", "-"): state for name, state in changed.items()}


def _restarted(lines):
    return [line.split()[1] for line in lines if line.startswith("restarted ")]


def test_the_way_back_names_what_does_not_come_back(tmp_path):
    states = {"migrate": ["exited healthy"], "postgres": DOWN, "safety-service": UP}
    lines = _walk(tmp_path, states)
    assert "postgres" in _restarted(lines) and "safety-service" not in _restarted(lines)
    assert lines[-3:] == ["migrate exited healthy", "postgres exited healthy", "safety-service running healthy"]


@pytest.mark.parametrize("answer", [["error"], ["paused healthy"], ["removing "], [""]], ids=str)
def test_the_way_back_restarts_nothing_that_may_still_run(tmp_path, answer):
    """A restart of a service that still runs loses the crisis that it could not store."""
    lines = _walk(tmp_path, _stack(safety_service=answer, postgres=DOWN), after={"postgres": UP})
    assert _restarted(lines) == ["postgres"], lines
    said, = (line for line in lines if line.startswith("safety-service:"))
    assert "LEFT ALONE" in said and (answer != ["error"] or "'no answer'" in said)
    assert {"error": "safety-service no answer"}.get(answer[0], f"safety-service {answer[0]}") in lines[lines.index(said) + 1:]


def test_the_way_back_restarts_nothing_when_docker_does_not_say_which_container(tmp_path):
    lines = _walk(tmp_path, _stack(safety_service=UP), ids={"safety-service": ["error"]})
    assert _restarted(lines) == [] and "safety-service no answer" in lines, lines
    said, = (line for line in lines if line.startswith("safety-service:"))
    assert "'no answer'" in said and "LEFT ALONE" in said


@pytest.mark.parametrize("missing", ["postgres", "notification-service", "safety-service", "migrate"])
def test_the_way_back_names_what_was_never_created(tmp_path, missing):
    """It holds nothing and will not come by waiting: to run the block again and again helps nobody."""
    lines = _walk(tmp_path, _stack(analytics_service=DOWN), ids={missing: ["never"]}, after={"analytics-service": UP})
    assert _restarted(lines) == ["analytics-service"] and f"{missing} no container" in lines, lines
    said, = (line for line in lines if line.startswith(f"{missing} has no container"))
    assert "LEFT ALONE" not in said and "may still run" not in " ".join(lines) and "step 2" in said


CREATE = "docker compose up -d --no-deps --no-build <service>"


def test_the_runbook_says_how_to_create_what_is_missing():
    second, = (line for line in _section(ALERTING, "### After a full disk").splitlines() if line.startswith("2. "))
    missing, = re.findall(r"\*\*`no container`.*?(?= `paused`)", second)
    assert CREATE in missing and "`SOLACE_IMAGE_TAG`" in missing and "`docker compose images`" in missing
    assert missing.index("Postgres") < missing.index("`migrate`") < missing.index("run the block again")
    # only for such a one: of one that has ended it still believes that it runs
    assert "no container`" in second.split("Do not use `docker compose up -d`", 1)[1]


@pytest.mark.parametrize("answer", ["exited healthy", "exited ", "dead ", "created ", "restarting unhealthy"])
def test_the_way_back_starts_what_has_certainly_ended(tmp_path, answer):
    lines = _walk(tmp_path, _stack(safety_service=[answer]), after={"safety-service": UP})
    assert _restarted(lines) == ["safety-service"], lines


def test_the_way_back_waits_for_a_store_also_while_docker_gives_no_answer(tmp_path):
    lines = _walk(tmp_path, _stack(postgres=DOWN, user_service=DOWN),
                  after={"postgres": ["error", "restarting ", "running starting", "running healthy"], "user-service": UP})
    assert _restarted(lines) == ["postgres", "user-service"]
    between = lines[lines.index("restarted postgres"):lines.index("restarted user-service")]
    assert between.count("sleep 5") == 3, lines


def test_the_way_back_starts_the_stores_and_then_those_that_page(tmp_path):
    lines = _walk(tmp_path, dict.fromkeys(_stack(), DOWN), after=dict.fromkeys(_stack(), UP))
    assert _restarted(lines)[:8] == list(FIRST)
    # each one once, also one that has a place at the front
    assert sorted(_restarted(lines)) == sorted(set(_stack()) - {"migrate"})


@pytest.mark.parametrize("broken", ["user-service", "loki", "alloy", "notification-service", "analytics-service"])
def test_what_nobody_needs_to_start_holds_up_nobody(tmp_path, broken):
    """A Loki with a damaged file must not hold back the page for five minutes, nor a service that people write to. Without
    user-service the pager still tells the fallback mailbox, and tries the clinicians again."""
    down = {broken.replace("-", "_"): ["restarting unhealthy"], "notification_service": DOWN, "safety_service": DOWN}
    lines = _walk(tmp_path, _stack(**down | {broken.replace("-", "_"): ["restarting unhealthy"]}),
                  after={"notification-service": UP, "safety-service": UP} if broken != "notification-service" else {"safety-service": UP})
    assert {"notification-service", "safety-service", broken} == set(_restarted(lines)), lines
    assert not [line for line in lines if line.startswith("sleep")], lines
    assert f"{broken} restarting unhealthy" in lines[-12:]
