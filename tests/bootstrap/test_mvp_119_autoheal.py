# tests/bootstrap/test_mvp_119_autoheal.py
"""MVP-119: a hung container is restarted and alerted; only a proxy that allows nothing but a restart sees the socket.

The rule's behaviour is in infrastructure/prometheus/tests/solace_rules_test.yml (promtool); the whole way on the full
stack is in tests/e2e/test_mvp_119_autoheal_restart.py. Here: the settings, every request the proxy may let through (against
a stand-in for Docker, so that a hole can harm nothing), what autoheal does with each answer of Docker, and real restarts
through the real Docker. Every autoheal that this file starts watches a label of its own: other stacks run on the same host."""
import http.client, json, re, secrets, shlex, socket, subprocess, time
from collections import Counter
from pathlib import Path
import pytest, yaml

from solace_testing.realinfra import load_compose_yaml

REPO = Path(__file__).resolve().parents[2]
PROXY, AUTOHEAL = "docker-socket-proxy", "autoheal"
PROXY_IMAGE = (
    "tecnativa/docker-socket-proxy:0.3.0@sha256:9e4b9e7517a6b660f2cc903a19b257b1852d5b3344794e3ea334ff00ae677ac2")
AUTOHEAL_IMAGE = (
    "willfarrell/autoheal:1.2.0@sha256:31f580ef0279eaced5b38d631b08c474d70d8403c1c2fdd6ddcf2e879d5f3f7c")
HAPROXY_CFG = REPO / "infrastructure/docker-socket-proxy/haproxy.cfg"
CFG_TARGET = "/usr/local/etc/haproxy/haproxy.cfg"
LOOP = REPO / "infrastructure/autoheal/autoheal.sh"
COMPOSE_FILES = ["docker-compose.yml", "docker-compose.prod.yml", "docker-compose.observability.yml", "docker-compose.backup.yml"]

def _compose(name="docker-compose.observability.yml"):
    return load_compose_yaml((REPO / name).read_text(encoding="utf-8"))

def _service(name):
    return _compose()["services"][name]

# --- autoheal -------------------------------------------------------------------------------------------------------

def test_autoheal_watches_labelled_containers_through_the_proxy():
    svc = _service(AUTOHEAL)
    env = svc["environment"]
    assert svc["image"] == AUTOHEAL_IMAGE and svc["restart"] == "unless-stopped"
    assert env["AUTOHEAL_CONTAINER_LABEL"] == "solace.autoheal"
    assert (env["AUTOHEAL_INTERVAL"], env["AUTOHEAL_START_PERIOD"]) == ("10", "215")
    # a unix socket, so it needs no network
    assert env["DOCKER_SOCK"] == "/sock/proxy.sock" and svc["network_mode"] == "none" and "networks" not in svc
    # our loop and not the one of the image, which restarts on an old list, one container after the other
    assert svc["volumes"] == ["docker_proxy_sock:/sock:ro", "./infrastructure/autoheal/autoheal.sh:/autoheal.sh:ro"]
    assert svc["entrypoint"] == ["/bin/sh", "/autoheal.sh"] and "command" not in svc and LOOP.is_file()
    # only its own compose project: other stacks run on the same host
    assert env["AUTOHEAL_PROJECT"].startswith("${COMPOSE_PROJECT_NAME:?")
    assert svc["tmpfs"] == ["/run/autoheal:size=1m"]     # its only place to write: without it the loop does not start
    assert svc["depends_on"] == {PROXY: {"condition": "service_healthy"}}

def test_a_restart_leaves_a_service_its_whole_grace_period():
    # safety-service and orchestrator-service hold crisis events in memory and write them while they stop. The API call
    # carries its own timeout, which replaces stop_grace_period; autoheal's default is 10 s, and curl gives up after 30 s.
    # Ours sends that of the container (WS-11.F6), and AUTOHEAL_DEFAULT_STOP_TIMEOUT for one that has none.
    env = _service(AUTOHEAL)["environment"]
    grace = [int(svc["stop_grace_period"].removesuffix("s")) for svc in _compose("docker-compose.yml")["services"].values()
             if "solace.autoheal" in (svc.get("labels") or {})]
    assert len(grace) == 9
    assert ".Config.StopTimeout" in LOOP.read_text(encoding="utf-8")
    assert int(env["AUTOHEAL_DEFAULT_STOP_TIMEOUT"]) >= min(grace)
    assert int(env["AUTOHEAL_LONGEST_STOP_TIMEOUT"]) >= max(grace)
    assert int(env["CURL_TIMEOUT"]) >= int(env["AUTOHEAL_LONGEST_STOP_TIMEOUT"]) + 30
    # a signal counts for the grace of its container and 30 s, and autoheal follows the events for as long before its
    # first restart
    assert int(env["AUTOHEAL_START_PERIOD"]) >= int(env["AUTOHEAL_LONGEST_STOP_TIMEOUT"]) + 30
    # `docker compose stop autoheal` waits for the restarts that Docker has already begun
    assert int(_service(AUTOHEAL)["stop_grace_period"].removesuffix("s")) > int(env["CURL_TIMEOUT"])

def test_a_slow_start_is_not_a_hang():
    # /live answers only when the start is over, which took a loaded host up to 106 s. A container that is restarted for
    # that starts again from nothing, for ever. A probe that succeeds ends this period at once.
    labelled = [svc for svc in _compose("docker-compose.yml")["services"].values() if "solace.autoheal" in (svc.get("labels") or {})]
    assert len(labelled) == 9
    for svc in labelled:
        assert int(svc["healthcheck"]["start_period"].removesuffix("s")) >= 180
        assert "/live" in " ".join(svc["healthcheck"]["test"])

def test_autoheal_reports_a_proxy_that_it_cannot_reach():
    # the image's own check asks whether a process named autoheal runs, and finds itself
    check = " ".join(_service(AUTOHEAL)["healthcheck"]["test"])
    assert "--unix-socket /sock/proxy.sock" in check and "/containers/json" in check and "pgrep" not in check

# --- the proxy ------------------------------------------------------------------------------------------------------

def test_only_the_proxy_mounts_the_docker_socket():
    holders = [n for f in COMPOSE_FILES for n, svc in _compose(f)["services"].items() if "docker.sock" in json.dumps(svc.get("volumes", []))]
    assert holders == [PROXY]
    svc = _service(PROXY)
    assert "/var/run/docker.sock:/var/run/docker.sock:ro" in svc["volumes"] and svc["image"] == PROXY_IMAGE
    assert svc["restart"] == "unless-stopped"     # without it autoheal reaches nothing, and nothing reports that

def test_the_proxy_is_on_an_internal_network_of_its_own():
    frag = _compose()
    assert "ports" not in frag["services"][PROXY] and frag["services"][PROXY]["networks"] == ["socketproxy"]
    assert frag["networks"]["socketproxy"] == {"internal": True}
    members = {n for f in COMPOSE_FILES for n, svc in _compose(f)["services"].items() if "socketproxy" in (svc.get("networks") or [])}
    assert members <= {PROXY, "alloy"}   # alloy: WS-04.14

def test_the_proxy_runs_our_rules_and_not_the_switches_of_its_image():
    # POST=0 refuses the restart too, and POST=1 with CONTAINERS=1 also lets create and exec through: the whole host
    svc = _service(PROXY)
    assert f"./infrastructure/docker-socket-proxy/haproxy.cfg:{CFG_TARGET}:ro" in svc["volumes"]
    assert "environment" not in svc
    # the image's entrypoint writes its own rules over that file first
    assert svc["entrypoint"] == ["haproxy", "-db", "-f", CFG_TARGET] and "command" not in svc

def test_every_path_rule_is_anchored_and_each_door_is_closed_by_default():
    text = "\n".join(line for line in HAPROXY_CFG.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#"))
    rules = re.findall(r"path_reg\s+(\S+)", text)
    assert rules and all(r.startswith("^") and r.endswith("$") for r in rules), rules
    frontends = re.split(r"^frontend ", text, flags=re.M)[1:]
    assert len(frontends) == 2 and all("http-request deny unless" in f for f in frontends)
    assert "http-request allow" not in text and "env(" not in text and "url_dec" not in text and " -i " not in text
    assert len([line for line in text.splitlines() if "restart" in line and "path_reg" in line]) == 1

@pytest.mark.parametrize("name", [PROXY, AUTOHEAL])
def test_both_are_confined(name):
    svc = _service(name)
    assert svc["cap_drop"] == ["ALL"] and "cap_add" not in svc and "privileged" not in svc
    assert svc["security_opt"] == ["no-new-privileges:true"] and svc["read_only"] is True
    assert svc["pids_limit"] == svc["deploy"]["resources"]["limits"]["pids"] == 64

# --- the alert and the runbook --------------------------------------------------------------------------------------

def _rule():
    doc = yaml.safe_load((REPO / "infrastructure/prometheus/rules/solace.yml").read_text(encoding="utf-8"))
    (rule,) = [r for g in doc["groups"] for r in g["rules"] if r["alert"] == "ContainerUnhealthy"]
    return rule

def test_container_unhealthy_rule():
    rule = _rule()
    assert "min by (service) (solace_background_task_up) == 0" in rule["expr"]
    assert 'changes(process_start_time_seconds{job="solace-services"}[15m])' in rule["expr"]
    assert rule["for"] == "1m" and rule["labels"] == {"severity": "page"}

def test_the_rule_uses_what_the_code_exports():
    from prometheus_client import REGISTRY
    from solace_infrastructure.runtime.metrics import BACKGROUND_TASK_UP
    (family,) = BACKGROUND_TASK_UP.describe()
    assert family.name in _rule()["expr"] and "service" in BACKGROUND_TASK_UP._labelnames
    assert "process_start_time_seconds" in {m.name for m in REGISTRY.collect()}

def _section(title):
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    return " ".join(doc.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0].split())

def test_the_runbook_explains_a_deploy_a_stop_and_whom_autoheal_touches():
    text = _section("ContainerUnhealthy")
    assert "deploy" in text and "silence add alertname=ContainerUnhealthy" in text
    # Prometheus cannot scrape a hung process, so the mail comes after the restart
    assert "after the restart" in text and "[ServiceNotReady](#servicenotready)" in text
    assert "of its own compose project" in text and "every compose project" not in text
    # Docker cannot take back a restart that has begun, so a stop by hand waits for autoheal first
    assert "Before you stop" in text and "docker compose stop autoheal && docker compose stop" in text
    assert "docker compose logs autoheal" in text and "docker compose stop autoheal" in text

# --- real containers ------------------------------------------------------------------------------------------------

def _project(tmp_path, override: dict, prefix):
    from deploy.env.registry import write_synthetic_env
    from tests.deploy.conftest import ComposeProject
    env_file, extra = tmp_path / "compose.env", tmp_path / "override.yml"
    write_synthetic_env(env_file, profile="dev", environment="development")
    with env_file.open("a", encoding="utf-8") as handle:   # compose resolves alertmanager too, which no test here starts
        handle.write("ALERTMANAGER_EMAIL_TO='ops@example.test'\nALERTMANAGER_SMTP_SMARTHOST='mailpit:1025'\n")
    extra.write_text(yaml.safe_dump(override), encoding="utf-8")
    return ComposeProject(f"solace-{prefix}-{secrets.token_hex(4)}", env_file,
                          files=["docker-compose.yml", "docker-compose.observability.yml", str(extra)])

def _rendered(project):
    return json.loads(project._check("config", project._call(["config", "--format", "json"])).stdout)["services"]

# A stand-in for Docker, made of the proxy's own image: it answers 200 to everything and says what reached it.
FAKE_DOCKER = """
defaults
    mode http
    timeout client 10s
    timeout connect 10s
    timeout server 10s
frontend docker
    bind /fake/docker.sock mode 666
    http-request return status 200 content-type text/plain lf-string "reached %[method] %[path]"
"""

@pytest.fixture(scope="module")
def doors(tmp_path_factory):
    """(unix, tcp): each sends requests ``(method, path, *curl options)`` to its door and returns [(status, body)]."""
    tmp_path = tmp_path_factory.mktemp("doors")
    (tmp_path / "fake.cfg").write_text(FAKE_DOCKER, encoding="utf-8")
    (tmp_path / "fake.cfg").chmod(0o644)
    project = _project(tmp_path, {
        "services": {
            "fake-docker": {"image": PROXY_IMAGE, "entrypoint": ["haproxy", "-db", "-f", "/fake.cfg"], "network_mode": "none",
                            "volumes": [f"{tmp_path / 'fake.cfg'}:/fake.cfg:ro", "fake_docker:/fake"]},
            PROXY: {"volumes": ["fake_docker:/fake"], "depends_on": ["fake-docker"],
                    # /var/run/docker.sock is mounted, and is this file: nothing here can reach the real one
                    "entrypoint": ["sh", "-c", f"sed s#/var/run/docker.sock#/fake/docker.sock# {CFG_TARGET} >/rules/haproxy.cfg"
                                               " && exec haproxy -db -f /rules/haproxy.cfg"], "tmpfs": ["/rules"]},
            "client": {"image": AUTOHEAL_IMAGE, "entrypoint": ["sleep", "3600"], "init": True,
                       "networks": ["socketproxy"], "volumes": ["docker_proxy_sock:/sock"]}},
        "volumes": {"fake_docker": {}}}, "ws0413-doors")
    try:
        project.up([PROXY, "client"])
        assert "docker.sock" not in project.call(PROXY, "cat", "/rules/haproxy.cfg").replace("/fake/docker.sock", "")
        def door(*target):
            def send(*requests):
                script = "".join(shlex.join(["curl", "-sS", "--path-as-is", "-m", "10", *(["--head"] if method == "HEAD" else ["-X", method]), *extra,
                                             "-w", "\n%{http_code}\n==\n", *target[:-1], target[-1] + path]) + "\n" for method, path, *extra in requests)
                answers = project.call("client", "sh", "-c", script).split("\n==\n")[:-1]
                assert len(answers) == len(requests)
                return [(int(status), body) for body, _, status in (answer.rpartition("\n") for answer in answers)]
            return send
        yield door("--unix-socket", "/sock/proxy.sock", "http://localhost"), door(f"http://{PROXY}:2375")
    finally:
        project.down()

ID = "0123456789abcdef" * 4
RESTART = f"/containers/{ID}/restart"
UNIX_ALLOWED = [("GET", "/containers/json"), ("GET", "/v1.45/containers/json"), ("GET", f"/containers/{ID}/json"),
                ("GET", "/events?since=1&until=2"), ("GET", "/v1.45/events"),
                ("POST", RESTART), ("POST", RESTART + "?t=60"), ("POST", "/v1.45/containers/solace-safety-service-1/restart")]
TCP_ALLOWED = [("GET", "/_ping"), ("HEAD", "/_ping"), ("GET", "/version"), ("GET", "/containers/json?all=1"), ("GET", f"/v1.45/containers/{ID}/json"),
               ("GET", f"/v1.45/containers/{ID}/logs?follow=1&stdout=1"), ("GET", "/v1.45/networks")]
DENIED = [
    # taking over the host or a container
    ("POST", "/containers/create"), ("POST", "/v1.45/containers/create?name=x"), ("POST", f"/containers/{ID}/exec"),
    ("POST", f"/exec/{ID}/start"), ("POST", f"/containers/{ID}/update"), ("POST", "/build"), ("POST", "/images/create?fromImage=x"),
    ("PUT", f"/containers/{ID}/archive?path=/"), ("POST", "/grpc"), ("POST", "/session"), ("POST", "/swarm/init"),
    # reading files, processes or what is typed
    ("GET", f"/containers/{ID}/archive?path=/run/secrets"), ("HEAD", f"/containers/{ID}/archive?path=/"), ("GET", f"/containers/{ID}/export"),
    ("GET", f"/containers/{ID}/top"), ("GET", f"/containers/{ID}/changes"), ("GET", f"/containers/{ID}/attach/ws"),
    ("POST", f"/containers/{ID}/attach"), ("GET", "/secrets"), ("GET", "/configs"), ("GET", "/info"), ("POST", "/events"), ("GET", "/events/"),
    ("GET", "/images/json"), ("GET", "/volumes"),
    # taking a service away
    ("POST", f"/containers/{ID}/stop"), ("POST", f"/containers/{ID}/kill"), ("POST", f"/containers/{ID}/pause"),
    ("POST", f"/containers/{ID}/start"), ("DELETE", f"/containers/{ID}?force=1"), ("POST", "/containers/prune"), ("POST", "/networks/prune"),
    # looking like an allowed path
    ("GET", RESTART), ("PUT", RESTART), ("DELETE", RESTART), ("POST", "/containers/json"), ("POST", f"/containers/{ID}/json"),
    ("POST", RESTART + "/"), ("POST", RESTART + "s"), ("POST", "/x" + RESTART), ("POST", "/" + RESTART), ("POST", RESTART.upper()),
    ("POST", f"/containers/{ID}/../create/restart/.."), ("POST", "/containers/../restart"), ("POST", "/containers//restart"),
    ("POST", f"/containers/{ID}/exec?x=/containers/{ID}/restart"), ("POST", f"/containers/{ID}/exec;/restart"),
    ("POST", f"/containers/{ID}%2Frestart"), ("POST", f"/containers/{ID}/%72estart"), ("GET", "/containers/json%2f..%2f..%2finfo"),
    ("GET", "/containers/json/"), ("GET", "/v1.45/v1.45/containers/json"), ("GET", "/"), ("GET", "/_ping/x")]

def _plain(request):
    return request[0], request[1].partition("?")[0].removeprefix("/v1.45")

@pytest.mark.integration
@pytest.mark.realinfra
def test_each_door_lets_only_its_own_requests_through(doors):
    unix, tcp = doors
    for send, allowed, others in ((unix, UNIX_ALLOWED, TCP_ALLOWED), (tcp, TCP_ALLOWED, UNIX_ALLOWED)):
        for (method, path), (status, body) in zip(allowed, send(*allowed), strict=True):
            assert status == 200, (method, path, status)
            assert method == "HEAD" or body == f"reached {method} {path.partition('?')[0]}"
        own = {("GET" if m == "HEAD" else m, p) for m, p in map(_plain, allowed)}
        denied = DENIED + [r for r in others if ("GET" if r[0] == "HEAD" else r[0], _plain(r)[1].replace("solace-safety-service-1", ID)) not in own]
        assert len(denied) > len(DENIED)
        for (method, path), (status, body) in zip(denied, send(*denied), strict=True):
            assert (status, "reached" in body) == (403, False), (method, path, status)

@pytest.mark.integration
@pytest.mark.realinfra
def test_no_door_forwards_an_upgrade_or_a_body(doors):
    # dockerd speaks h2c for gRPC: behind a 101 the proxy only copies bytes, and no rule is asked again. A body has no use
    # in any allowed request, and is where two parsers can disagree about the end of one.
    unix, tcp = doors
    extras = ([], ["-H", "Connection: Upgrade, HTTP2-Settings", "-H", "Upgrade: h2c", "-H", "HTTP2-Settings: AAMAAABkAARAAAAAAAIAAAAA"],
              ["-H", "Upgrade: tcp"], ["--data", "x=1"], ["-H", "Transfer-Encoding: chunked", "--data", "x"],
              # as a number of 32 bits these two are 0 or less
              ["-H", "Content-Length: 2147483648"], ["-H", "Content-Length: 4294967296"], ["-H", "Content-Length: 1"],
              # HTTP/2 can carry a body that no header announces, and no client here needs it
              ["--http2-prior-knowledge", "--data", "x=1", "-H", "Content-Length:"], ["--http2-prior-knowledge"])
    for send, method, path in ((unix, "POST", RESTART), (unix, "GET", "/containers/json"), (tcp, "GET", "/_ping")):
        assert [status for status, _ in send(*((method, path, *extra) for extra in extras))] == [200] + [403] * 9, path
        # Docker's own client says so when it has no body
        assert [status for status, _ in send((method, path, "-H", "Content-Length: 0"), (method, path, "--http1.0"))] == [200, 200], path

# Each container is on the list as unhealthy, and this is what Docker says about it a moment later.
SAYS = {"hung": ("running", "unhealthy"), "reloaded": ("running", "unhealthy"), "recovered": ("running", "healthy"), "restarted": ("running", "starting"),
        "stopped": ("exited", "unhealthy"), "paused": ("paused", "unhealthy"), "terminated": ("running", "unhealthy"), "killed": ("running", "unhealthy"),
        "patient": ("running", "unhealthy")}
SIGNALS = {"reloaded": 1, "terminated": 15, "killed": 9, "patient": 15}
# The grace of a container that has one of its own, as compose gives it to each (WS-11.F6). The others have none here.
GRACE = {"patient": 185}

# What Docker answers when it is asked for the events of the last seconds (polls), and what it sends to one who follows them.
EVENTS = {
    "first": "only the first poll has the signals: Docker keeps 256 events and then forgets",
    "later": "only a later poll has them: a stop can begin after the list was read",
    "followed": "no poll has them: 256 other events came in between",
    "never": "nobody ever sees them",
    "aged": "every poll has them, one sent 75 s ago (a stop with 60 s of grace still waits), one 100 s ago (it is over), and one "
            "200 s ago, of a container with 185 s of grace",
    "failed": "nobody ever sees them, and the first restart of each container fails (Docker or the proxy answers 500)",
    "error": "Docker does not answer",
}
SIGNALLED = {"terminated", "killed", "patient"}
LEFT_ALONE = {"first": SIGNALLED, "later": SIGNALLED, "followed": SIGNALLED, "never": set(), "aged": {"terminated", "patient"},
              "failed": set()}

def _answers(events):
    ids = {name: f"{i:x}" * 64 for i, name in enumerate(SAYS, start=1)}
    def answer(body, condition, status=200, kind="string"):
        return f"    http-request return status {status} content-type application/json {kind} '{body}' if {{ {condition} }}\n"
    listed = json.dumps([{"Id": i, "Names": [f"/x-{name}-1"], "State": "running", "Labels": {}} for name, i in ids.items()])
    def signals(**ago):
        return " ".join(json.dumps({"Type": "container", "Action": "kill", "time": "AGO", "Actor": {"ID": ids[name], "Attributes": {
            "signal": str(signal)}}}).replace('"AGO"', f"%[date(-{ago.get(name, 0)})]") for name, signal in SIGNALS.items())
    rules = answer(listed, "path /containers/json")
    # /events/followed: the request without an end (see set-path below)
    if events == "error":
        rules += answer("{}", "path_beg /events", 500)
    elif events == "aged":
        rules += answer(signals(terminated=75, killed=100, patient=200), "path /events", kind="lf-string")
    elif events == "followed":
        rules += answer(signals(), "path /events/followed", kind="lf-string")
    elif events == "failed":
        rules += answer("{}", "method POST } { sc0_http_req_cnt eq 1", 500)
    elif events != "never":
        rules += answer(signals(), f"path /events }} {{ sc0_http_req_cnt {'eq' if events == 'first' else 'gt'} 1", kind="lf-string")
    rules += answer("{}", "path_beg /events")
    for name, (status, health) in SAYS.items():
        rules += answer(json.dumps({"Id": ids[name], "State": {"Status": status, "Health": {"Status": health}},
                                    "Config": {"StopTimeout": GRACE[name]} if name in GRACE else {}}), f"path /containers/{ids[name]}/json")
    return ids, ("global\n    log stdout format raw daemon\n    tune.bufsize 65536\ndefaults\n    mode http\n    log global\n    timeout client 10s\n"
                 '    timeout connect 10s\n    timeout server 10s\nfrontend docker\n    log-format "%HM %HU"\n    bind /sock/proxy.sock mode 660\n'
                 "    bind :2375\n    stick-table type string len 80 size 100 expire 1h store http_req_cnt\n"
                 "    http-request set-path /events/followed if { path /events } !{ url_param(until) -m found }\n    http-request track-sc0 path\n"
                 f"{rules}    http-request return status 204 if METH_POST\n    http-request return status 200\n")

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("events", list(EVENTS))
def test_autoheal_asks_docker_again_before_each_restart(tmp_path, events):
    ids, cfg = _answers(events)
    (tmp_path / "fake.cfg").write_text(cfg, encoding="utf-8")
    (tmp_path / "fake.cfg").chmod(0o644)
    project = _project(tmp_path, {"services": {
        PROXY: {"entrypoint": ["haproxy", "-db", "-f", "/fake.cfg"], "volumes": [f"{tmp_path / 'fake.cfg'}:/fake.cfg:ro"]},
        # followed: some time to follow before the first restart, as in the compose file
        AUTOHEAL: {"environment": {"AUTOHEAL_START_PERIOD": "8" if events == "followed" else "0", "AUTOHEAL_INTERVAL": "1"}}}}, "ws0413-says")
    def restarted():
        asked = re.findall(r"POST /containers/(\w+)/restart\?t=(\d+)", project._call(["logs", "--no-color", PROXY]).stdout)
        assert all(int(t) == GRACE.get(name, 60) for name, i in ids.items() for a, t in asked if a == i)
        return Counter(name for name, i in ids.items() for a, _ in asked if a == i)
    def log():
        proc = project._call(["logs", "--no-color", AUTOHEAL])
        return proc.stdout + proc.stderr
    try:
        project.up([AUTOHEAL])
        if events != "error":
            hung = {"hung", "reloaded", *SIGNALLED} - LEFT_ALONE[events]
            times = 2 if events == "failed" else 1      # one that failed is asked for again in the next round, not after 90 s
            _wait("autoheal did not restart the hung containers", lambda: all(restarted()[name] >= times for name in hung), 45)
            time.sleep(6)
            # once each, although they stay unhealthy on the list and no event tells of our own restart
            assert restarted() == dict.fromkeys(hung, times)
            assert log().count("the restart failed") == (len(hung) if events == "failed" else 0)
            assert f"/x-hung-1 ({ids['hung'][:12]}) found to be unhealthy - Restarting container now with 60s timeout" in log()
            for name in LEFT_ALONE[events]:
                assert f"/x-{name}-1 ({ids[name][:12]}) is being stopped" in log()
        else:       # it cannot see who is being stopped, so it touches nothing, and says so
            _wait("autoheal did not report Docker's error", lambda: "Docker did not answer" in log())
            time.sleep(4)
            assert not restarted()
    finally:
        project.down()

def _docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=180, check=check).stdout.strip()

def _state(name):
    return json.loads(_docker("inspect", "-f", "{{json .State}}", name))

def _wait(what, probe, timeout=90):
    deadline = time.monotonic() + timeout
    while not probe():
        assert time.monotonic() < deadline, what
        time.sleep(1)

@pytest.fixture
def healer(tmp_path, request):
    """The real proxy and autoheal of the compose files on the real Docker; autoheal watches only this test's own label and project."""
    label = f"solace.test.{secrets.token_hex(6)}"
    project = _project(tmp_path, {"services": {AUTOHEAL: {"environment": {
        "AUTOHEAL_CONTAINER_LABEL": label, "AUTOHEAL_START_PERIOD": "1", "AUTOHEAL_INTERVAL": getattr(request, "param", "2")}}}}, "ws0413-heal")
    env = _rendered(project)[AUTOHEAL]["environment"]
    assert env["AUTOHEAL_CONTAINER_LABEL"] == label     # or it would restart containers of the other stacks here
    assert env["AUTOHEAL_PROJECT"] == project.name
    started = []
    def patient(name, *labels, on_term="sleep 12; touch /saved; exit 0", of=project.name, retries=2):
        # never healthy in its first life, and well after a restart; it needs 12 s to put its work away before it stops
        script = f"trap '{on_term}' TERM; [ -e /seen ] && touch /well; touch /seen; while :; do sleep 1; done"
        full = f"{project.name}-{name}"
        started.append(full)
        _docker("run", "-d", "--name", full, "--network", "none", "--label", f"com.docker.compose.project={of}",
                *(x for v in labels for x in ("--label", v)), "--health-cmd", "test -e /well",
                "--health-interval", "1s", "--health-retries", str(retries), "--entrypoint", "sh", AUTOHEAL_IMAGE, "-c", script)
        return full
    try:
        yield project, label, patient
    finally:
        for name in started:
            _docker("rm", "-f", "-v", name, check=False)
        project.down()

def _stop_autoheal(project):
    """Stops it like the runbook does. It must end by itself (0) and not be killed at the end of its grace (137)."""
    container = project._call(["ps", "-aq", AUTOHEAL]).stdout.strip()
    begun = time.monotonic()
    project._check("stop", project._call(["stop", AUTOHEAL]))
    ended = _state(container)
    assert (ended["Status"], ended["ExitCode"]) == ("exited", 0), f"after {time.monotonic() - begun:.0f} s"
    return time.monotonic() - begun

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("healer", ["10"], indirect=True)     # the interval of the compose file
def test_autoheal_stops_at_once_when_no_restart_is_running(healer):
    # the runbook stops autoheal first and then the hung service, and every deploy and `docker compose down` stops it too
    project, _, _ = healer
    project.up([AUTOHEAL])
    time.sleep(5)                       # it follows the events now, and sleeps until the next round
    assert _stop_autoheal(project) < 20

@pytest.mark.integration
@pytest.mark.realinfra
def test_autoheal_restarts_an_unhealthy_container_and_no_other(healer):
    project, label, patient = healer
    sick, stranger, stopped = patient("sick", f"{label}=true"), patient("stranger", "solace.other=true"), patient("stopped", f"{label}=true")
    neighbour = patient("neighbour", f"{label}=true", of=f"{project.name}-2")      # the same service of another stack on this host
    before = {}
    for name in (sick, stranger, stopped, neighbour):
        _wait(f"{name} never became unhealthy", lambda name=name: _state(name)["Health"]["Status"] == "unhealthy")
        before[name] = _state(name)["StartedAt"]
    _docker("kill", stopped)
    project.up([AUTOHEAL])              # --wait: both are healthy, so autoheal reaches Docker through the proxy
    _wait("autoheal did not restart the sick container", lambda: _state(sick)["Health"]["Status"] == "healthy")
    # a restart by the API does not raise RestartCount, only one by the restart policy does
    assert _state(sick)["StartedAt"] != before[sick]
    _docker("exec", sick, "test", "-e", "/saved")      # autoheal's default timeout would have killed it after 10 s
    time.sleep(6)                       # three more rounds
    for other in (stranger, neighbour):
        assert _state(other)["StartedAt"] == before[other] and _state(other)["Status"] == "running"
    assert _state(stopped)["Status"] == "exited" and _state(stopped)["StartedAt"] == before[stopped]
    log = project._call(["logs", "--no-color", AUTOHEAL]).stdout
    assert sick in log and stranger not in log and stopped not in log and neighbour not in log
    assert _stop_autoheal(project) < 20     # its restart is over

def _forget_the_events(container):
    """300 events that change nothing (an exec that is never started), so that Docker forgets the older ones."""
    docker = http.client.HTTPConnection("localhost", timeout=60)
    docker.sock = socket.socket(socket.AF_UNIX)
    docker.sock.connect("/var/run/docker.sock")
    try:
        for _ in range(300):
            docker.request("POST", f"/containers/{container}/exec", json.dumps({"Cmd": ["true"]}), {"Content-Type": "application/json"})
            answer = docker.getresponse()
            assert answer.status == 201, answer.read()
            answer.read()
    finally:
        docker.close()

HANGS = ":"         # a hung process does nothing with TERM and is killed at the end of its grace

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("healer,busy", [("2", False), ("10", True)], indirect=["healer"], ids=["quiet_host", "busy_host"])
def test_a_hung_container_that_somebody_stops_stays_stopped(healer, busy):
    project, label, patient = healer
    noisy = patient("noisy", "solace.other=true") if busy else None
    project.up([AUTOHEAL])
    hung = patient("hung", f"{label}=true", on_term=HANGS, retries=5)
    before = _state(hung)["StartedAt"]
    # unhealthy after 5 s and running for 15 more: autoheal looks at it several times while the stop waits
    stop = subprocess.Popen(["docker", "stop", "-t", "20", hung], stdout=subprocess.DEVNULL)
    if busy:    # the signal of the stop is gone before autoheal looks again
        def signals():
            return _docker("events", "--since", "60s", "--until", "0s", "--filter", "event=kill", "--filter", f"container={hung}")
        _wait("the stop sent no signal", signals, 10)
        _forget_the_events(noisy)
        assert signals() == ""
    _wait("the container never became unhealthy during its stop", lambda: _state(hung)["Health"]["Status"] == "unhealthy", 15)
    assert _state(hung)["Running"]
    assert stop.wait(timeout=90) == 0
    time.sleep(6)
    after = _state(hung)
    assert after["Status"] == "exited" and after["StartedAt"] == before
    log = project._call(["logs", "--no-color", AUTOHEAL]).stdout
    assert f"/{hung} (" in log and "is being stopped" in log and "Restarting container now" not in log

@pytest.mark.integration
@pytest.mark.realinfra
def test_a_hung_container_delays_no_other_and_autoheal_stops_only_after_its_restart(healer):
    project, label, patient = healer
    hung = patient("hung", f"{label}=true", on_term=HANGS)
    before = _state(hung)["StartedAt"]
    project.up([AUTOHEAL])
    def log():
        return project._call(["logs", "--no-color", AUTOHEAL]).stdout
    _wait("autoheal did not see the hung container", lambda: hung in log())
    begun = time.monotonic()
    quick = patient("quick", f"{label}=true", on_term="exit 0")
    first = _state(quick)["StartedAt"]
    _wait("the hung container held up the restart of the other one", lambda: _state(quick)["StartedAt"] != first, 30)
    assert _state(hung)["StartedAt"] == before and time.monotonic() - begun < 50     # it still has its 60 s
    assert log().count("Restarting container now") == 2      # one for each: the restart that runs is not asked for again
    # Docker does not take back a restart that has begun, so this must not return before it is over
    # (also when it is told twice)
    _docker("kill", "-s", "TERM", project._call(["ps", "-aq", AUTOHEAL]).stdout.strip())
    _wait("autoheal did not notice the stop", lambda: "Stopping, after the restarts" in log(), 20)
    _stop_autoheal(project)
    assert time.monotonic() - begun > 40 and _state(hung)["StartedAt"] != before
    _docker("stop", "-t", "1", hung)
    time.sleep(3)
    assert _state(hung)["Status"] == "exited"

@pytest.mark.integration
@pytest.mark.realinfra
def test_the_real_docker_is_closed_behind_the_proxy(healer):
    project, _, patient = healer
    own = patient("target", "solace.other=true")
    project.up([AUTOHEAL])
    def send(method, path):
        return project.call(AUTOHEAL, "curl", "-s", "-o", "/dev/null", "-m", "30", "-w", "%{http_code}", "-X", method, "--unix-socket",
                            "/sock/proxy.sock", f"http://localhost{path}")
    assert send("GET", f"/containers/{own}/json") == "200"
    started = _state(own)["StartedAt"]
    for method, path in (("POST", "stop"), ("POST", "kill"), ("POST", "exec"), ("GET", "archive?path=/etc"), ("POST", "pause")):
        assert send(method, f"/containers/{own}/{path}") == "403", path
    assert send("POST", "/containers/create") == send("GET", "/_ping") == "403"
    assert _state(own)["Status"] == "running" and _state(own)["StartedAt"] == started
    assert send("POST", f"/containers/{own}/restart?t=1") == "204" and _state(own)["StartedAt"] != started
    # the restart is on record, a look at the list is not (there is one every few seconds)
    log = project._call(["logs", "--no-color", PROXY]).stdout
    assert f"POST /containers/{own}/restart" in log and "/exec" in log and '"GET /containers/json' not in log
    for name in (PROXY, AUTOHEAL):
        status = project.call(name, "cat", "/proc/1/status")
        assert "CapEff:\t0000000000000000" in status and "CapBnd:\t0000000000000000" in status and "NoNewPrivs:\t1" in status, name
        assert "Read-only file system" in project.exec(name, "sh", "-c", "touch /probe"), name
    assert "Read-only file system" in project.exec(AUTOHEAL, "sh", "-c", "touch /sock/probe")

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_the_confined_alertmanager_starts_and_can_write_only_its_data(tmp_path, profile):
    # compose refuses to start a read-only container with an inline secret, and `config` accepts it: only a start shows it
    from deploy.env.registry import SECRET_READER_UIDS, write_synthetic_env
    from tests.deploy.conftest import PROFILES, ComposeProject, strict_env_file
    env_file = tmp_path / "am.env"
    if profile == "strict":
        secrets_dir = Path(strict_env_file(env_file)["SOLACE_SECRETS_DIR"])
        password = secrets_dir / "ALERTMANAGER_SMTP_PASSWORD"
        subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{secrets_dir}:/s", "--entrypoint", "sh", AUTOHEAL_IMAGE, "-c",
                        f"chown {SECRET_READER_UIDS['alertmanager']} /s/{password.name} && chmod 0400 /s/{password.name}"], check=True, timeout=120)
    else:
        write_synthetic_env(env_file, profile="dev", environment="development")
        with env_file.open("a", encoding="utf-8") as handle:
            handle.write("ALERTMANAGER_EMAIL_TO='ops@example.test'\nALERTMANAGER_EMAIL_FROM='alerts@example.test'\n"
                         "ALERTMANAGER_SMTP_SMARTHOST='mailpit:1025'\nALERTMANAGER_SMTP_REQUIRE_TLS='false'\n")
    p = ComposeProject(f"solace-ws0413-am-{secrets.token_hex(4)}", env_file, files=[*PROFILES[profile], "docker-compose.observability.yml"])
    try:
        p.up(["alertmanager"])
        status = p.call("alertmanager", "cat", "/proc/1/status")
        assert "CapEff:\t0000000000000000" in status and "CapBnd:\t0000000000000000" in status and "NoNewPrivs:\t1" in status
        writable = p.call("alertmanager", "sh", "-c", "for d in / /etc /bin /tmp /var /home /etc/alertmanager /run/alertmanager /alertmanager; "
                          'do [ -d "$d" ] && touch "$d/probe" 2>/dev/null && echo "$d"; done; true').split()
        if profile == "strict":
            assert writable == ["/run/alertmanager", "/alertmanager"]
            assert "Read-only file system" in p.exec("alertmanager", "touch", "/etc/probe")
        else:
            assert {"/run/alertmanager", "/alertmanager"} <= set(writable) and not {"/", "/etc", "/bin", "/var"} & set(writable)
    finally:
        p.down()
