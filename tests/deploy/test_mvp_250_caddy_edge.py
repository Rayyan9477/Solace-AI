# tests/deploy/test_mvp_250_caddy_edge.py
"""MVP-250 (+IF-18 edge rules): health checks probe /live with failure tolerance and retry windows;
internal paths are never routed; site addresses come from env; Caddy holds only its own variables."""
import base64, json, re, socket, ssl, struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bcrypt
import pytest
from tests.deploy.conftest import REPO

CADDYFILE = (REPO / "Caddyfile").read_text(encoding="utf-8")
# WS-03.F1: every never-routed entry is a prefix (SEC-1), and /ready and /health are never routed (owner ruling)
NEVER = ("/metrics*", "/docs*", "/redoc*", "/openapi.json*", "/status*", "/ready*", "/health*", "/api/v1/internal*")

def _proxy_block(upstream: str) -> str:
    m = re.search(rf"reverse_proxy\s+{re.escape(upstream)}\s*\{{(.*?)\n\s*\}}", CADDYFILE, re.S)
    assert m, upstream
    return m.group(1)

@pytest.mark.parametrize("upstream", ["orchestrator-service:8000", "user-service:8001"])
def test_health_checks_probe_live_and_tolerate_one_slow_probe(upstream):
    block = _proxy_block(upstream)
    assert "health_uri /live" in block and "/health" not in block
    assert int(re.search(r"health_fails\s+(\d+)", block).group(1)) >= 3
    assert "lb_try_duration" in block

def test_site_addresses_come_from_env():
    assert "{$CADDY_API_SITE}" in CADDYFILE and "{$CADDY_AUTH_SITE}" in CADDYFILE
    assert "api.{$DOMAIN}" not in CADDYFILE and "kafka.{$DOMAIN}" not in CADDYFILE

def test_internal_paths_are_blocked_and_no_access_log():
    snippet = re.search(r"\(never_routed\)\s*\{(.*?)\n\}", CADDYFILE, re.S).group(1)
    for path in NEVER:
        assert path in snippet, path
    # no access log in any site. WS-03.F4: the global options block configures the default logger (it removes the
    # request's URI and headers from error lines), which is no access log
    sites = re.sub(r"\A(?:[ \t]*(?:#[^\n]*)?\n)*\{\n.*?\n\}\n", "", CADDYFILE, count=1, flags=re.S)
    assert sites != CADDYFILE and not re.search(r"^\s*log\b", sites, re.M)

def test_caddy_runs_in_both_profiles_with_minimal_env(render):
    dev, strict = render("dev"), render("strict")
    assert "caddy" in dev.services and all(p["host_ip"] == "127.0.0.1" for p in dev.services["caddy"]["ports"])
    assert set(strict.services["caddy"]["environment"]) <= {"DOMAIN", "CADDY_ADMIN_EMAIL", "BASIC_AUTH_HASH_FILE", "CADDY_API_SITE", "CADDY_AUTH_SITE", "GOMEMLIMIT"}
    assert strict.services["caddy"]["environment"]["CADDY_API_SITE"] == f"api.{strict.env['DOMAIN']}"

@pytest.mark.integration
@pytest.mark.realinfra
def test_adapted_config_blocks_metrics_before_proxying(caddy_adapt):
    cfg = caddy_adapt({"CADDY_API_SITE": "http://api.example.test", "CADDY_AUTH_SITE": "http://auth.example.test",
                       "DOMAIN": "example.test", "CADDY_ADMIN_EMAIL": "ops@example.test",
                       "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"})
    text = json.dumps(cfg)
    assert '"uri": "/live"' in text and '"try_duration"' in text
    assert text.index('"/metrics*"') < text.index('"orchestrator-service:8000"')
    assert not any("logs" in server for server in cfg["apps"]["http"]["servers"].values())   # no access log

# --- WS-03.5 additions ------------------------------------------------------------------------------
import secrets  # noqa: E402,I001  (below the brief's verbatim block)
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
from tests.deploy.conftest import CADDY_IMAGE, _free_port  # noqa: E402

API_SITE_ENV = {"CADDY_API_SITE": "http://api.example.test", "CADDY_AUTH_SITE": "http://auth.example.test",
                "DOMAIN": "example.test", "CADDY_ADMIN_EMAIL": "ops@example.test",
                "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"}

def _site_routes(cfg: dict, host: str) -> list:
    """The handler list of the one server route whose host matcher names ``host``."""
    for server in cfg["apps"]["http"]["servers"].values():
        for route in server.get("routes", []):
            if any(host in m.get("host", []) for m in route.get("match", [])):
                return route["handle"]
    raise AssertionError(f"no site for {host}")

def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)

def _first_handler_order(handlers) -> list:
    """Handler names in document order (static_response, reverse_proxy, ...)."""
    return [n["handler"] for n in _walk(handlers) if "handler" in n]

@pytest.mark.parametrize("upstream", ["orchestrator-service:8000", "user-service:8001"])
def test_health_check_and_retry_windows_match_the_brief(upstream):
    block = _proxy_block(upstream)
    expected = {"health_interval": "10s", "health_timeout": "5s", "health_fails": "3", "health_passes": "1",
                "lb_try_duration": "10s", "lb_try_interval": "250ms"}
    found = {k: v for k, v in re.findall(r"^\s*(\w+)\s+(\S+)\s*$", block, re.M) if k in expected}
    assert found == expected

def test_both_sites_import_never_routed_first_inside_a_route():
    # route{} keeps literal order: the 404 must come before the proxy, in both sites
    for upstream in ("orchestrator-service:8000", "user-service:8001"):
        m = re.search(rf"route\s*\{{\s*import never_routed\s+reverse_proxy\s+{re.escape(upstream)}", CADDYFILE)
        assert m, upstream

def test_no_dev_only_vhost_and_no_wildcard_trust():
    code = "\n".join(line.split("#", 1)[0] for line in CADDYFILE.splitlines())
    assert "kafka-ui" not in code and "kafka." not in code
    # Caddy must not trust a client's X-Forwarded-For: the app trusts exactly one hop (Caddy's)
    assert "trusted_proxies" not in code

def test_dev_edge_listens_on_loopback_8088_with_http_sites(render):
    caddy = render("dev").services["caddy"]
    assert [(p["host_ip"], str(p["published"]), p["target"]) for p in caddy["ports"]] == [("127.0.0.1", "8088", 8088)]
    env = caddy["environment"]
    assert (env["CADDY_API_SITE"], env["CADDY_AUTH_SITE"]) == ("http://api.localhost:8088", "http://auth.localhost:8088")
    assert caddy["image"] == CADDY_IMAGE and set(caddy["networks"]) == {"frontend", "backend"}
    assert {s: d["condition"] for s, d in caddy["depends_on"].items()} == {
        "orchestrator-service": "service_started", "user-service": "service_started"}

def test_dev_basic_auth_hash_is_a_real_bcrypt_hash_intact_through_compose(render, registry):
    import bcrypt
    value = render("dev").container_env("caddy")["BASIC_AUTH_HASH"]
    row = next(v for v in registry if v.name == "BASIC_AUTH_HASH")
    assert value == row.dev_default and re.fullmatch(r"\$2[aby]\$\d\d\$[./A-Za-z0-9]{53}", value)
    # the hash of a discarded random password: no guessable dev password opens the dashboards
    for guess in ("admin", "password", "solace", "changeme", "dev", ""):
        assert not bcrypt.checkpw(guess.encode(), value.encode()), guess

def test_strict_edge_publishes_80_443_only_and_uses_plain_hosts(render):
    caddy = render("strict").services["caddy"]
    ports = sorted((str(p["published"]), p["target"], p.get("protocol", "tcp")) for p in caddy["ports"])
    assert ports == [("443", 443, "tcp"), ("80", 80, "tcp")]   # no udp: HTTP/3 is off (WS-03.12)
    env, domain = caddy["environment"], render("strict").env["DOMAIN"]
    assert env["CADDY_AUTH_SITE"] == f"auth.{domain}"
    assert not env["CADDY_API_SITE"].startswith("http")   # automatic HTTPS applies only to a plain host

def test_strict_site_addresses_ignore_an_env_override(render):
    # strict never takes CADDY_API_SITE/CADDY_AUTH_SITE from the env file (no http:// edge in production)
    r = render("strict", overrides={"CADDY_API_SITE": "http://evil.example.test", "CADDY_AUTH_SITE": "http://evil.example.test"})
    env = r.services["caddy"]["environment"]
    assert (env["CADDY_API_SITE"], env["CADDY_AUTH_SITE"]) == (f"api.{r.env['DOMAIN']}", f"auth.{r.env['DOMAIN']}")

@pytest.mark.parametrize("source", ["DOMAIN", "BASIC_AUTH_HASH", "CADDY_ADMIN_EMAIL"])
def test_strict_render_requires_edge_sources(render, source):
    from deploy.env.compose_render import ComposeRenderError
    if source == "BASIC_AUTH_HASH":   # a file (MVP-349): nothing stands in for an absent one
        assert render("strict", drop=[source]).missing_secret_files() == [source]
        return
    with pytest.raises(ComposeRenderError, match=source):
        render("strict", drop=[source])

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("host,upstreams", [
    # WS-03.6: crisis alerts first. WS-13.F12: the sign-in of the page of the clinicians
    ("api.example.test", ["notification-service:8003", "user-service:8001", "orchestrator-service:8000"]),
    ("auth.example.test", ["user-service:8001"])])
def test_adapted_never_routed_precedes_the_proxy_in_both_sites(caddy_adapt, host, upstreams):
    handlers = _site_routes(caddy_adapt(API_SITE_ENV), host)
    paths = [p for n in _walk(handlers) for m in n.get("match", []) if isinstance(m, dict) for p in m.get("path", [])]
    for path in NEVER:
        assert path in paths, path
    order = _first_handler_order(handlers)
    assert order.index("static_response") < order.index("reverse_proxy")
    proxies = [n for n in _walk(handlers) if n.get("handler") == "reverse_proxy"]
    assert [[u["dial"] for u in p["upstreams"]] for p in proxies] == [[u] for u in upstreams]
    for proxy in proxies:
        active = proxy["health_checks"]["active"]
        assert (active["uri"], active["passes"], active["fails"]) == ("/live", 1, 3)

@pytest.mark.integration
@pytest.mark.realinfra
def test_adapted_strict_sites_are_plain_hosts(caddy_adapt):
    cfg = caddy_adapt({**API_SITE_ENV, "CADDY_API_SITE": "api.example.test", "CADDY_AUTH_SITE": "auth.example.test"})
    # plain hosts: Caddy serves them on :443 with automatic HTTPS (and redirects :80)
    listens = {a for s in cfg["apps"]["http"]["servers"].values() for a in s["listen"]}
    assert ":443" in listens
    assert _site_routes(cfg, "api.example.test") and _site_routes(cfg, "auth.example.test")

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_dev_edge_answers_404_for_internal_paths():
    """The dev Caddyfile boots in the pinned image; internal paths 404 at the edge, the rest reach the proxy."""
    docker = shutil.which("docker") or "docker"
    port, name = _free_port(), f"ws035-caddy-{secrets.token_hex(4)}"
    env = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088",
           "DOMAIN": "localhost", "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid",
           "BASIC_AUTH_HASH": API_SITE_ENV["BASIC_AUTH_HASH"]}
    cmd = [docker, "run", "-d", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:8088",
           "-v", f"{(REPO / 'Caddyfile').as_posix()}:/etc/caddy/Caddyfile:ro"]
    for key, value in env.items():
        cmd += ["-e", f"{key}={value}"]
    # S603: a docker argv list (no shell) built from the test's own literals
    subprocess.run([*cmd, CADDY_IMAGE], check=True, capture_output=True, timeout=120)  # noqa: S603

    def status(host: str, path: str) -> int:
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Host": f"{host}:8088"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310 (a loopback http URL)
                return resp.status
        except urllib.error.HTTPError as exc:
            return exc.code
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                status("api.localhost", "/metrics")
                break
            except (urllib.error.URLError, ConnectionError, OSError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        for host in ("api.localhost", "auth.localhost"):
            for path in ("/metrics", "/metrics/x", "/docs", "/redoc", "/openapi.json", "/status",
                         "/api/v1/internal/x", "/METRICS", "/%6Detrics"):
                assert status(host, path) == 404, (host, path)
        # a public path is proxied: no upstream on this network, so the proxy answers 502/503
        assert status("api.localhost", "/api/v1/chat") in (502, 503)
    finally:
        subprocess.run([docker, "rm", "-f", name], capture_output=True, timeout=60, check=False)  # noqa: S603

# --- WS-03.F1 (W0-close review SEC-1; owner ruling: /ready and /health never routed) -------------------
# Starlette compiles an exact route such as /metrics to ^/metrics$ and matches it with re.match, and Python's $
# also matches just before a trailing newline, so GET /metrics%0A (decoded /metrics\n) reached the app past an
# exact never-routed entry. Caddy's path matcher lowercases and cleans the decoded path and treats a single
# trailing * as a prefix match, so a prefix entry covers every suffix and case variant.
import http.client  # noqa: E402
import urllib.parse  # noqa: E402

NEVER_BASES = tuple(p[:-1] for p in NEVER)
# suffixes (decoded control characters, slash, dot, space, path parameter) and case or encoding of the base
_VARIANT_SUFFIXES = ("", "/", "/x", "%0A", "%0a", "%0D%0A", "%0D", "%09", "%0B", "%0C", "%1F", "%7F", "%20",
                     "%2F", "%2e", ".", ";x", "%3B", "%3Bx")

def _never_routed_snippet() -> str:
    return re.search(r"\(never_routed\)\s*\{(.*?)\n\}", CADDYFILE, re.S).group(1)

def _never_routed_paths() -> list:
    return re.search(r"@never_routed\s+path\s+([^\n]+)", _never_routed_snippet()).group(1).split()

def _variants(base: str) -> list:
    out = [base + suffix for suffix in _VARIANT_SUFFIXES]
    out += [base.upper(), base.title(), "/" + base, "/./" + base[1:], "/x/.." + base, base + "/../" + base.rsplit("/", 1)[1],
            "/%" + format(ord(base[1]), "02X") + base[2:]]   # e.g. /%6Detrics
    return out

def test_every_never_routed_entry_is_a_prefix():
    # exactly the bases, each as a prefix: no exact entry is left for a %0A (or other suffix) to slip past
    assert sorted(_never_routed_paths()) == sorted(NEVER)

def test_live_stays_routed_and_is_the_only_health_route():
    # /live stays public (an uptime monitor and Caddy's own active checks); /ready and /health do not
    assert not any("/live".startswith(p.rstrip("*")) for p in _never_routed_paths())
    for base in ("/ready", "/health"):
        assert base + "*" in _never_routed_paths(), base

def test_control_characters_in_a_path_are_refused_before_the_proxy():
    # defence in depth for every exact route (public ones too): a decoded control character never reaches an app
    snippet = _never_routed_snippet()
    assert re.search(r"@control_characters\s+path_regexp\s+\[\[:cntrl:\]\]\s*$", snippet, re.M)
    assert re.search(r"^\s*respond\s+@control_characters\s+400\s*$", snippet, re.M)
    # the never-routed 404 comes first, so a never-routed path answers 404 whatever its suffix
    assert snippet.index("respond @never_routed 404") < snippet.index("respond @control_characters 400")

def _raw_status(port: int, host: str, path: str) -> int:
    """One GET with ``path`` sent as is (no client-side normalisation or re-encoding)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", f"{host}:8088")
        conn.endheaders()
        response = conn.getresponse()
        response.read()
        return response.status
    finally:
        conn.close()

def _start_dev_edge() -> tuple:
    """The repo Caddyfile in the pinned image on a loopback port, dev (plain-HTTP) sites; (docker, name, port)."""
    docker = shutil.which("docker") or "docker"
    port, name = _free_port(), f"ws03f1-caddy-{secrets.token_hex(4)}"
    env = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088",
           "DOMAIN": "localhost", "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid",
           "BASIC_AUTH_HASH": API_SITE_ENV["BASIC_AUTH_HASH"]}
    cmd = [docker, "run", "-d", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:8088",
           "-v", f"{(REPO / 'Caddyfile').as_posix()}:/etc/caddy/Caddyfile:ro"]
    for key, value in env.items():
        cmd += ["-e", f"{key}={value}"]
    subprocess.run([*cmd, CADDY_IMAGE], check=True, capture_output=True, timeout=120)  # noqa: S603
    deadline = time.monotonic() + 60
    while True:
        try:
            _raw_status(port, "api.localhost", "/metrics")
            return docker, name, port
        except OSError:
            if time.monotonic() >= deadline:
                subprocess.run([docker, "rm", "-f", name], capture_output=True, timeout=60, check=False)  # noqa: S603
                raise
            time.sleep(1)

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_edge_answers_404_for_every_never_routed_variant():
    docker, name, port = _start_dev_edge()
    try:
        leaked = []
        for host in ("api.localhost", "auth.localhost"):
            for base in NEVER_BASES:
                for path in _variants(base):
                    status = _raw_status(port, host, path)
                    if status != 404:
                        leaked.append((host, path, status))
        assert leaked == []
    finally:
        subprocess.run([docker, "rm", "-f", name], capture_output=True, timeout=60, check=False)  # noqa: S603

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_edge_refuses_control_characters_and_still_proxies_live():
    docker, name, port = _start_dev_edge()
    try:
        for host in ("api.localhost", "auth.localhost"):
            for path in ("/live%0A", "/api/v1/chat%0A", "/api/v1/auth/login%0D%0A", "/x%00", "/x%7F"):
                assert _raw_status(port, host, path) == 400, (host, path)
            # /live is still proxied: no upstream on this network, so the proxy answers 502/503 (never 404 or 400)
            assert _raw_status(port, host, "/live") in (502, 503), host
    finally:
        subprocess.run([docker, "rm", "-f", name], capture_output=True, timeout=60, check=False)  # noqa: S603

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("sites", [("http://api.example.test", "http://auth.example.test"),
                                   ("api.example.test", "auth.example.test")], ids=["dev", "strict"])
def test_caddy_validate_accepts_the_caddyfile(sites):
    docker = shutil.which("docker") or "docker"
    env = {**API_SITE_ENV, "CADDY_API_SITE": sites[0], "CADDY_AUTH_SITE": sites[1]}
    cmd = [docker, "run", "--rm", "--network", "none", "-v", f"{(REPO / 'Caddyfile').as_posix()}:/etc/caddy/Caddyfile:ro"]
    for key, value in env.items():
        cmd += ["-e", f"{key}={value}"]
    cmd += [CADDY_IMAGE, "caddy", "validate", "--config", "/etc/caddy/Caddyfile", "--adapter", "caddyfile"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",  # noqa: S603
                          timeout=300, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "Valid configuration" in proc.stdout + proc.stderr

# --- WS-03.F4: the edge keeps secrets out of its log and its own credentials away from the upstreams ---------------

# the reference of docker-compose.yml
GRAFANA_IMAGE = "grafana/grafana:10.1.0@sha256:047c1c5aa6fef257b6c2516f95c8fcd9f28707c201c6413dd78328b6cbedff6f"
EDGE_PASSWORD = "synthetic-edge-password"
_EDGE_BASIC = "Basic " + base64.b64encode(f"admin:{EDGE_PASSWORD}".encode()).decode()


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    # S603: a docker argv list (no shell) built from the test code's own arguments
    return subprocess.run([shutil.which("docker") or "docker", *args], capture_output=True, text=True,  # noqa: S603
                          encoding="utf-8", errors="replace", timeout=300, check=check)


class _Edge:
    """The repo Caddyfile in the pinned image on a private network: dev API and auth sites, and the dashboard sites of
    ``grafana.localhost`` and ``jaeger.localhost`` on HTTPS with Caddy's internal CA. Removes what it started."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.network = f"ws03f4-{secrets.token_hex(4)}"
        self.name = f"{self.network}-caddy"
        self.containers: list = []
        _docker("network", "create", self.network)
        # a request through a published port reaches the edge from the gateway: the client address of these tests
        self.client = _docker("network", "inspect", self.network, "-f", "{{(index .IPAM.Config 0).Gateway}}").stdout.strip()

    def run(self, name: str, image: str, *options: str, command: tuple = ()) -> str:
        full = name if name == self.name else f"{self.network}-{name}"
        _docker("run", "-d", "--name", full, "--network", self.network, *options, image, *command)
        self.containers.append(full)
        return full

    def echo(self, aliases: list, port: int) -> None:
        """An upstream that answers with the Authorization header it got, and with secrets in its response headers.
        /big.bin is a download that no socket buffer holds."""
        big = self.tmp_path / "big.bin"
        with big.open("wb") as f:
            f.truncate(64 * 1024 * 1024)
        big.chmod(0o644)
        config = self.tmp_path / f"echo-{port}.Caddyfile"
        config.write_text("{\n    admin off\n}\n:%d {\n    header Location https://example.test/?code=SYNTHETIC-LOCATION-CODE\n"
                          '    header X-Session-Token SYNTHETIC-RESPONSE-TOKEN\n    header X-Seen-Client {header.X-Forwarded-For}\n'
                          '    handle /big.bin {\n        root * /srv\n        file_server\n    }\n'
                          '    handle {\n        respond "AUTH=[{header.Authorization}]"\n    }\n}\n'
                          % port, encoding="utf-8")
        config.chmod(0o644)
        options = [o for alias in aliases for o in ("--network-alias", alias)]
        self.run(f"echo-{port}", CADDY_IMAGE, *options, "-v", f"{config.as_posix()}:/etc/caddy/Caddyfile:ro",
                 "-v", f"{big.as_posix()}:/srv/big.bin:ro")

    def start(self, *, dead: tuple = (), debug: bool = False) -> None:
        caddyfile = REPO / "Caddyfile"
        if debug:
            caddyfile = self.tmp_path / "Caddyfile"
            text = CADDYFILE.replace("\n{\n", "\n{\n    debug\n", 1)
            assert text != CADDYFILE
            caddyfile.write_text(text, encoding="utf-8")
            caddyfile.chmod(0o644)
        hashed = bcrypt.hashpw(EDGE_PASSWORD.encode(), bcrypt.gensalt(4)).decode()
        env = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088",
               "DOMAIN": "localhost", "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid", "BASIC_AUTH_HASH": hashed}
        options = ["-p", "127.0.0.1::8088", "-p", "127.0.0.1::443", "-v", f"{caddyfile.as_posix()}:/etc/caddy/Caddyfile:ro"]
        for key, value in env.items():
            options += ["-e", f"{key}={value}"]
        for upstream in dead:   # the name resolves and nothing listens: the connection is refused
            options += ["--add-host", f"{upstream}:127.0.0.1"]
        self.run(self.name, CADDY_IMAGE, *options)
        self.http = int(_docker("port", self.name, "8088/tcp").stdout.split(":")[-1])
        self.https = int(_docker("port", self.name, "443/tcp").stdout.split(":")[-1])
        deadline = time.monotonic() + 60
        while True:
            try:
                _raw_status(self.http, "api.localhost", "/metrics")
                root = _docker("exec", self.name, "cat", "/data/caddy/pki/authorities/local/root.crt").stdout
                self.tls = ssl.create_default_context(cadata=root)
                for site in ("grafana.localhost", "jaeger.localhost"):
                    self.request("GET", site, "/")   # without credentials: the edge's own 401, no upstream
                return
            except (OSError, subprocess.CalledProcessError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    def request(self, method: str, host: str, path: str, headers: dict | None = None, body: str | None = None) -> tuple:
        """(status, body, headers) of one request; the dashboard hosts over verified TLS."""
        if host.startswith(("grafana.", "jaeger.")):
            conn = http.client.HTTPSConnection(host, self.https, context=self.tls, timeout=60)
            conn.sock = self.tls.wrap_socket(socket.create_connection(("127.0.0.1", self.https), timeout=60),
                                             server_hostname=host)
        else:
            conn = http.client.HTTPConnection("127.0.0.1", self.http, timeout=60)
        try:
            conn.request(method, path, body=body, headers={"Host": host, **(headers or {})})
            response = conn.getresponse()
            return response.status, response.read().decode(errors="replace"), response.headers
        finally:
            conn.close()

    def abort(self, port: int, data: bytes) -> bytes:
        """Send ``data``, read the start of the answer and reset the connection."""
        with socket.create_connection(("127.0.0.1", port), timeout=60) as sock:
            sock.sendall(data)
            answer = sock.recv(1024)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        return answer

    def leave_downloads(self) -> str:
        """Leave a download halfway until the log says that a write to the client failed, and return the log. When
        Caddy notices first that the client has gone, it logs ``reading: context canceled``, which names nobody."""
        ending, errors = "aborting with incomplete response", []
        for attempt in range(1, 21):
            assert self.abort(self.http, _DOWNLOAD).startswith(b"HTTP/1.1 200")
            deadline = time.monotonic() + 30   # the line comes after the client has gone
            while len(errors) < attempt and time.monotonic() < deadline:
                time.sleep(0.2)
                log = self.logs()
                errors = [json.loads(line)["error"] for line in log.splitlines() if ending in line]
            if any(error.startswith("writing: write tcp ") for error in errors):
                return log
        pytest.fail(f"no write to the client failed in 20 downloads: {errors}")

    def logs(self) -> str:
        done = _docker("logs", self.name)
        return done.stdout + done.stderr

    def close(self) -> None:
        for name in self.containers:
            _docker("rm", "-f", "-v", name, check=False)
        _docker("network", "rm", self.network, check=False)


@pytest.fixture
def edge(tmp_path):
    started = _Edge(tmp_path)
    try:
        yield started
    finally:
        started.close()


_UPGRADE = {"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13",
            "Sec-WebSocket-Key": "c3ludGhldGljLXdzLWtleQ=="}
# (host, path, headers): what a chat client, a clinician, Google and an operator send
_SECRET_REQUESTS = [
    ("api.localhost", "/api/v1/orchestrator/ws/11111111-1111-1111-1111-111111111111",
     {**_UPGRADE, "Sec-WebSocket-Protocol": "solace.v1, bearer.SYNTHETIC-ACCESS-TOKEN"}),
    ("api.localhost", "/api/v1/notifications/crisis-alerts/ack/SYNTHETIC-ACK-TOKEN",
     {"Referer": "https://example.test/SYNTHETIC-REFERER-TOKEN", "X-Api-Key": "SYNTHETIC-API-KEY"}),
    ("auth.localhost", "/api/v1/auth/oauth/google/callback?code=SYNTHETIC-CODE&state=SYNTHETIC-STATE",
     {"Cookie": "session=SYNTHETIC-COOKIE", "Authorization": "Bearer SYNTHETIC-BEARER"}),
    ("grafana.localhost", "/d/x?auth_token=SYNTHETIC-DASHBOARD-TOKEN", {"Authorization": _EDGE_BASIC}),
    ("jaeger.localhost", "/search?token=SYNTHETIC-JAEGER-TOKEN", {"Authorization": _EDGE_BASIC}),
    ("grafana.localhost", "/?k=SYNTHETIC-REFUSED-TOKEN",
     {"Authorization": "Basic " + base64.b64encode(b"admin:SYNTHETIC-WRONG-PASSWORD").decode()}),
]


# an answer that the client leaves halfway
_DOWNLOAD = b"GET /big.bin HTTP/1.1\r\nHost: auth.localhost\r\n\r\n"
_CLIENT_FIELDS = {"uri", "headers", "remote_ip", "client_ip", "remote", "remote_addr", "user_agent"}


def _assert_nothing_secret(log: str, client: str) -> None:
    # "$2" starts a bcrypt hash; the client address counts in every line, also inside a message or an error text
    for needle in ("SYNTHETIC", EDGE_PASSWORD, _EDGE_BASIC.split()[1], "c3ludGhldGljLXdzLWtleQ", "$2a$", "$2b$", client):
        assert needle not in log, [line for line in log.splitlines() if needle in line][:3]
    for line in log.splitlines():
        entry = json.loads(line) if line.startswith("{") else {}
        request = entry.get("request", {}) if str(entry.get("logger", "")).startswith("http.") else {}
        assert not _CLIENT_FIELDS & set(request), entry
        assert not _CLIENT_FIELDS & set(entry), entry


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_dead_upstream_puts_no_token_address_or_header_into_the_edge_log(edge):
    edge.start(dead=("orchestrator-service", "notification-service", "user-service", "grafana", "jaeger"))
    with ThreadPoolExecutor(len(_SECRET_REQUESTS)) as pool:   # each waits out lb_try_duration
        statuses = list(pool.map(lambda r: edge.request("GET", r[0], r[1], r[2])[0], _SECRET_REQUESTS))
    assert all(s in (502, 503) for s in statuses[:-1]) and statuses[-1] == 401, statuses
    log = edge.logs()
    errors = [json.loads(line) for line in log.splitlines() if '"logger":"http.log.error"' in line]
    assert len(errors) >= 5 and all(e["request"]["method"] == "GET" and e["status"] in (502, 503) for e in errors)
    _assert_nothing_secret(log, edge.client)


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_edge_log_stays_free_of_secrets_at_debug_level(edge):
    """An operator who adds ``debug`` to find a fault: refused logins, dead upstreams and live round trips."""
    edge.echo(["user-service", "grafana", "jaeger"], 8001)
    edge.start(dead=("orchestrator-service", "notification-service"), debug=True)
    with ThreadPoolExecutor(len(_SECRET_REQUESTS)) as pool:
        list(pool.map(lambda r: edge.request("GET", r[0], r[1], r[2]), _SECRET_REQUESTS))
    assert edge.request("GET", "auth.localhost", "/live")[2]["X-Seen-Client"] == edge.client
    edge.abort(edge.https, b"GET / HTTP/1.1\r\n\r\n")   # no TLS: the handshake fails
    with socket.create_connection(("127.0.0.1", edge.https), timeout=60) as sock, pytest.raises(ssl.SSLError):
        edge.tls.wrap_socket(sock, server_hostname="other.example.test")   # a name the edge has no certificate for
    log = edge.leave_downloads()
    assert '"level":"debug"' in log and "upstream roundtrip" in log and "matched certificate in cache" in log
    assert "no certificate matching TLS ClientHello" in log
    _assert_nothing_secret(log, edge.client)


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_client_that_leaves_a_download_is_not_named_in_the_edge_log(edge):
    """Without ``debug``: the error text of the broken connection held both of its addresses."""
    edge.echo(["user-service"], 8001)
    edge.start(dead=("orchestrator-service", "notification-service"))
    assert edge.request("GET", "auth.localhost", "/live")[2]["X-Seen-Client"] == edge.client
    log = edge.leave_downloads()
    errors = [json.loads(line).get("error", "") for line in log.splitlines()]
    broken = [error for error in errors if error.startswith("writing: write tcp ")]   # the cause stays readable
    assert broken and all("->peer:" in error for error in broken), errors
    _assert_nothing_secret(log, edge.client)


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_stray_certificate_challenge_does_not_name_its_client_in_the_edge_log(edge):
    """Strict sites, without ``debug``: anyone can ask for a challenge path, and Caddy warns about an unknown one."""
    hashed = bcrypt.hashpw(EDGE_PASSWORD.encode(), bcrypt.gensalt(4)).decode()
    env = {"CADDY_API_SITE": "api.example.test", "CADDY_AUTH_SITE": "auth.example.test", "DOMAIN": "example.test",
           "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid", "BASIC_AUTH_HASH": hashed}
    # no network at all, so no certificate is asked for outside
    _docker("run", "-d", "--name", edge.name, "--network", "none", "-v", f"{(REPO / 'Caddyfile').as_posix()}:/etc/caddy/Caddyfile:ro",
            *(o for key, value in env.items() for o in ("-e", f"{key}={value}")), CADDY_IMAGE)
    edge.containers.append(edge.name)
    warning = "looking up info for HTTP challenge"
    deadline = time.monotonic() + 60
    while warning not in edge.logs() and time.monotonic() < deadline:
        _docker("exec", edge.name, "wget", "-qO-", "-U", "SYNTHETIC-AGENT", "--header", "Host: api.example.test",
                "http://127.0.0.1/.well-known/acme-challenge/SYNTHETIC-CHALLENGE", check=False)
        time.sleep(1)
    lines = [line for line in edge.logs().splitlines() if warning in line]
    assert lines and json.loads(lines[0])["host"] == "api.example.test"
    _assert_nothing_secret("\n".join(lines), "127.0.0.1")


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_edge_credentials_stop_at_the_edge(edge):
    edge.echo(["grafana"], 3000)
    edge.echo(["jaeger"], 16686)
    edge.start()
    for host in ("grafana.localhost", "jaeger.localhost"):
        status, body, _ = edge.request("GET", host, "/", {"Authorization": _EDGE_BASIC})
        assert (status, body) == (200, "AUTH=[]"), host
        assert edge.request("GET", host, "/")[0] == 401, host   # the edge still asks


@pytest.mark.integration
@pytest.mark.realinfra
def test_an_operator_can_log_in_to_grafana_after_several_page_views(edge):
    """The edge password differs from Grafana's admin password, as in the runbook: a forwarded one locked ``admin``."""
    edge.run("grafana", GRAFANA_IMAGE, "--network-alias", "grafana",
             "-e", "GF_SECURITY_ADMIN_PASSWORD=synthetic-grafana-password")
    edge.start()
    browser = {"Authorization": _EDGE_BASIC}   # a browser sends it with every request of the site
    deadline = time.monotonic() + 120
    while edge.request("GET", "grafana.localhost", "/api/health", browser)[0] != 200:
        assert time.monotonic() < deadline, "grafana did not start"
        time.sleep(2)
    for _ in range(8):
        edge.request("GET", "grafana.localhost", "/", browser)
    status, body, headers = edge.request(
        "POST", "grafana.localhost", "/login", {**browser, "Content-Type": "application/json"},
        json.dumps({"user": "admin", "password": "synthetic-grafana-password"}))
    assert status == 200, body
    session = "; ".join(c.split(";")[0] for c in headers.get_all("Set-Cookie"))
    status, body, _ = edge.request("GET", "grafana.localhost", "/api/user", {**browser, "Cookie": session})
    assert status == 200 and json.loads(body)["login"] == "admin", body
