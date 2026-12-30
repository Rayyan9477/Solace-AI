"""MVP-115: the edge bounds request bodies and slow clients, and no longer promises rate limiting it does not do."""
import json
import re

import pytest

from tests.deploy.conftest import REPO

CADDYFILE = (REPO / "Caddyfile").read_text(encoding="utf-8")

def test_no_false_rate_limit_claim():
    assert "rate_limit" not in CADDYFILE and "Per-IP rate limit" not in CADDYFILE

def test_bodies_and_timeouts_are_bounded():
    assert len(re.findall(r"request_body\s*\{\s*max_size\s+1MB\s*\}", CADDYFILE)) >= 2
    assert re.search(r"read_header\s+10s", CADDYFILE) and re.search(r"read_body\s+30s", CADDYFILE)
    assert CADDYFILE.count("response_header_timeout 30s") >= 2

@pytest.mark.integration
@pytest.mark.realinfra
def test_adapted_limits(caddy_adapt):
    text = json.dumps(caddy_adapt({"CADDY_API_SITE": "http://api.example.test", "CADDY_AUTH_SITE": "http://auth.example.test",
                                   "DOMAIN": "example.test", "CADDY_ADMIN_EMAIL": "ops@example.test",
                                   "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"}))
    assert '"max_size": 1000000' in text or '"max_size": 1048576' in text
    assert '"read_header_timeout"' in text and '"response_header_timeout"' in text

# --- additions (W4-W5 readiness, WS-03.12): all three app proxies, and the limits on a running edge ----------
import http.client  # noqa: E402,I001  (below the brief's verbatim block)
import secrets  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import ssl  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from tests.deploy.conftest import CADDY_IMAGE, _free_port  # noqa: E402

MAX_BODY = 1_000_000
SECOND = 1_000_000_000  # Caddy's JSON durations are nanoseconds
ENV = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088",
       "DOMAIN": "localhost", "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid",
       "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"}
UPSTREAM_IMAGE = "python:3.12-slim"
BATCH_ANSWER_SECONDS = 105  # docs/api/orchestrator.md: how long a client waits for a batch of 10 messages
# The three app proxies: upstream, its site and a public path of it (dev host names).
PROXIES = {"orchestrator-service:8000": ("api.localhost:8088", "/api/v1/orchestrator/chat"),
           "notification-service:8003": ("api.localhost:8088", "/api/v1/notifications/crisis-alerts/ack/t"),
           "user-service:8001": ("auth.localhost:8088", "/api/v1/auth/login")}
# Stands in for the three app services: /live, a POST that counts its body, an upgrade that echoes the raw stream,
# /batch, which answers after 45 s, and /hang, which never sends response headers in time.
UPSTREAM = '''
import threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def answer(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Upgrade", "").lower() == "websocket":
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.end_headers()
            while data := self.connection.recv(1024):
                self.connection.sendall(data)
            self.close_connection = True
            return
        if self.path.endswith("/hang"):
            time.sleep(60)
        self.answer(b"ok")

    def do_POST(self):  # reads the whole body, chunked or not, as an app does, before it answers
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            got = 0
            while line := self.rfile.readline().strip():
                if not (size := int(line, 16)):
                    break
                got += len(self.rfile.read(size))
                self.rfile.readline()
            else:
                self.close_connection = True
                return
        else:
            left = int(self.headers.get("Content-Length", 0))
            got = 0
            while got < left and (chunk := self.rfile.read(min(65536, left - got))):
                got += len(chunk)
        if self.path.endswith("/batch"):
            time.sleep(45)
        self.answer(str(got).encode())

for port in (8000, 8001, 8003):
    threading.Thread(target=ThreadingHTTPServer(("", port), Handler).serve_forever).start()
'''

def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)

@pytest.mark.integration
@pytest.mark.realinfra
def test_adapted_limits_cover_every_app_site_and_proxy(caddy_adapt):
    cfg = caddy_adapt({**ENV, "CADDY_API_SITE": "http://api.example.test", "CADDY_AUTH_SITE": "http://auth.example.test"})
    for server in cfg["apps"]["http"]["servers"].values():
        assert (server["read_header_timeout"], server["read_timeout"], server["idle_timeout"]) == (
            10 * SECOND, 30 * SECOND, 120 * SECOND)
        assert server["protocols"] == ["h1", "h2"]  # Caddy applies none of the limits above to HTTP/3
    sites = {h: r["handle"] for s in cfg["apps"]["http"]["servers"].values() for r in s["routes"]
             for m in r.get("match", []) for h in m.get("host", [])}
    proxies = []
    for host in ("api.example.test", "auth.example.test"):
        nodes = list(_walk(sites[host]))
        assert [n.get("max_size") for n in nodes if n.get("handler") == "request_body"] == {
            "api.example.test": [MAX_BODY, 128 * 1024], "auth.example.test": [MAX_BODY]}[host], host
        proxies += [n for n in nodes if n.get("handler") == "reverse_proxy"]
    limits = {p["upstreams"][0]["dial"]: (p["transport"]["dial_timeout"] / SECOND,
                                          p["transport"]["response_header_timeout"] / SECOND) for p in proxies}
    assert limits == {"notification-service:8003": (5, 30), "orchestrator-service:8000": (5, 110), "user-service:8001": (5, 30)}
    # Repeat only what never reached the service (WS-13.F11). By default every failed GET is sent again for 10 s.
    assert [p["load_balancing"].get("retry_match") for p in proxies] == [[{"expression": "false"}]] * 4  # user-service on both sites
    # -1 keeps a cancelled client context away from the proxy: Caddy 2.8 turns that into an empty 200 (test below)
    assert {p["upstreams"][0]["dial"]: p.get("flush_interval") for p in proxies} == dict.fromkeys(PROXIES, -1)

def test_the_edge_waits_for_a_batch_as_long_as_the_api_documents():
    document = (REPO / "docs" / "api" / "orchestrator.md").read_text(encoding="utf-8")
    assert f"wait {BATCH_ANSWER_SECONDS} seconds for 10 messages" in document
    block = CADDYFILE.split("reverse_proxy orchestrator-service:8000 {", 1)[1]
    wait = re.search(r"response_header_timeout\s+(\d+)s", block)
    assert wait and int(wait[1]) > BATCH_ANSWER_SECONDS

def test_only_the_orchestrator_proxy_is_tied_to_the_turn_timeout():
    before, orchestrator, after = re.split(r"(reverse_proxy orchestrator-service:8000 \{.*?\n        \})", CADDYFILE, flags=re.S)
    assert "ORCHESTRATOR_TURN_TIMEOUT_SECONDS" in orchestrator
    assert "ORCHESTRATOR_TURN_TIMEOUT_SECONDS" not in before + after

def _docker(*args: str, check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess:
    # S603: a docker argv list (no shell) built from the test's own literals
    return subprocess.run([shutil.which("docker") or "docker", *args], capture_output=True, check=check,  # noqa: S603
                          timeout=timeout)

def _start_caddy(name: str, caddyfile, env: dict, ports: list, network: str | None = None) -> None:
    args = ["run", "-d", "--rm", "--name", name, "-v", f"{caddyfile.as_posix()}:/etc/caddy/Caddyfile:ro"]
    for published in ports:
        args += ["-p", published]
    for key, value in env.items():
        args += ["-e", f"{key}={value}"]
    if network:
        args += ["--network", network]
    _docker(*args, CADDY_IMAGE)

def _status(port: int, method: str, path: str, body=None, *, chunked: bool = False, host: str = "api.localhost:8088") -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        try:
            conn.request(method, path, body=body, headers={"Host": host}, encode_chunked=chunked)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the edge may answer and close before it has read everything
        return conn.getresponse().status
    finally:
        conn.close()

@pytest.fixture(scope="module")
def edge(tmp_path_factory):
    """The repo Caddyfile (dev sites) in the pinned image, in front of a stand-in upstream; yields the port."""
    tag = f"ws0312-{secrets.token_hex(4)}"
    script = tmp_path_factory.mktemp("upstream") / "upstream.py"
    script.write_text(UPSTREAM, encoding="utf-8")
    port = _free_port()
    _docker("network", "create", tag)
    try:
        _docker("run", "-d", "--rm", "--name", f"{tag}-up", "--network", tag,
                "--network-alias", "orchestrator-service", "--network-alias", "user-service",
                "--network-alias", "notification-service", "-v", f"{script.as_posix()}:/upstream.py:ro",
                UPSTREAM_IMAGE, "python", "/upstream.py", timeout=600)
        _start_caddy(f"{tag}-caddy", REPO / "Caddyfile", ENV, [f"127.0.0.1:{port}:8088"], tag)
        deadline = time.monotonic() + 60
        while True:
            try:
                if _status(port, "GET", "/live") == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            assert time.monotonic() < deadline, "the edge did not come up"
            time.sleep(1)
        yield port
    finally:
        _docker("rm", "-f", f"{tag}-caddy", f"{tag}-up", check=False)
        _docker("network", "rm", tag, check=False)

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_edge_bounds_the_request_body(edge):
    assert _status(edge, "POST", "/api/v1/chat", b"x" * MAX_BODY) == 200
    assert _status(edge, "POST", "/api/v1/chat", b"x" * (MAX_BODY + 1)) == 413
    # no Content-Length to judge by: the limit counts the bytes as they arrive
    assert _status(edge, "POST", "/api/v1/chat", iter([b"x" * 65536] * 20), chunked=True) == 413

def _unfinished(port: int, request: bytes) -> tuple[float, bytes]:
    """Send an unfinished request; return how long the edge waits before it closes the connection, and its answer."""
    answer = b""
    with socket.create_connection(("127.0.0.1", port), timeout=50) as sock:
        sock.sendall(request)
        start = time.monotonic()
        try:
            while chunk := sock.recv(4096):
                answer += chunk
        except ConnectionResetError:
            pass
        return time.monotonic() - start, answer

def _post(host: str, path: str, rest: str) -> bytes:
    return f"POST {path} HTTP/1.1\r\nHost: {host}\r\n{rest}".encode()

def _websocket_echo_after(port: int, seconds: float) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=30) as sock:
        sock.sendall(b"GET /api/v1/orchestrator/ws/s HTTP/1.1\r\nHost: api.localhost:8088\r\nUpgrade: websocket\r\n"
                     b"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                     b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = sock.recv(4096)
            assert chunk, head
            head += chunk
        assert head.startswith(b"HTTP/1.1 101"), head
        time.sleep(seconds)  # silent for longer than read_header, read_body and response_header_timeout
        sock.sendall(b"still-there")
        return sock.recv(64)

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_edge_times_out_slow_peers_and_keeps_websockets(edge):
    slow_headers = b"GET /live HTTP/1.1\r\nHost: api.localhost:8088\r\n"
    host, alerts = PROXIES["notification-service:8003"]

    def hang() -> tuple[int, float]:
        start = time.monotonic()
        return _status(edge, "GET", f"{alerts}/hang", host=host), time.monotonic() - start

    with ThreadPoolExecutor(max_workers=3) as pool:
        stream = pool.submit(_websocket_echo_after, edge, 42)
        headers = pool.submit(_unfinished, edge, slow_headers)
        hung = pool.submit(hang)
        assert stream.result() == b"still-there"
        waited, answer = headers.result()
        assert 8 < waited < 25 and not answer.startswith(b"HTTP/1.1 2"), (waited, answer)
        status, hung_for = hung.result()
        assert status == 504 and 25 < hung_for < 45, (status, hung_for)

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_edge_never_answers_success_for_an_unfinished_body(edge):
    """The app never got the whole request, so a 2xx would tell a client that a lost message or acknowledgement was
    taken. Without flush_interval -1 in a proxy, Caddy 2.8 answers it with an empty 200 (2.10 at times: a race)."""
    unfinished = {"length": "Content-Length: 1000\r\n\r\nxxx", "no body": "Content-Length: 1000\r\n\r\n",
                  "chunked": "Transfer-Encoding: chunked\r\n\r\n3\r\nxxx\r\n"}
    cases = {(upstream, kind): _post(host, path, rest) for upstream, (host, path) in PROXIES.items()
             for kind, rest in unfinished.items()}
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        results = dict(zip(cases, pool.map(lambda request: _unfinished(edge, request), cases.values()), strict=True))
    assert all(25 < waited < 45 for waited, _ in results.values()), results
    lines = {case: answer.split(b"\r\n", 1)[0] for case, (_, answer) in results.items()}
    assert all(re.match(rb"HTTP/1\.1 [45]\d\d ", line) for line in lines.values()), lines

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_edge_delivers_a_batch_answer_that_is_slower_than_the_body_limit(edge):
    # 45 s: longer than read_body and than the wait of the other two proxies
    assert _status(edge, "POST", "/api/v1/orchestrator/batch", b"[]") == 200

def _throwaway_tls(protocol: str) -> ssl.SSLContext:
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE  # the edge's own throwaway CA
    context.set_alpn_protocols([protocol])
    return context

def _alt_svc(port: int, server_name: str) -> str | None:
    """The Alt-Svc header, by which Caddy offers HTTP/3, of a path that the edge answers itself."""
    with (socket.create_connection(("127.0.0.1", port), timeout=10) as raw,
          _throwaway_tls("http/1.1").wrap_socket(raw, server_hostname=server_name) as sock):
        sock.sendall(f"GET /metrics HTTP/1.1\r\nHost: {server_name}\r\nConnection: close\r\n\r\n".encode())
        response = http.client.HTTPResponse(sock)
        response.begin()
        assert response.status == 404
        return response.getheader("Alt-Svc")

def _h2_settings(port: int, server_name: str) -> dict:
    """The SETTINGS that the TLS edge sends first on an HTTP/2 connection."""
    context = _throwaway_tls("h2")
    with (socket.create_connection(("127.0.0.1", port), timeout=10) as raw,
          context.wrap_socket(raw, server_hostname=server_name) as sock):
        assert sock.selected_alpn_protocol() == "h2"
        sock.sendall(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" + bytes([0, 0, 0, 4, 0, 0, 0, 0, 0]))
        data = b""
        while len(data) < 9 or len(data) < 9 + int.from_bytes(data[:3], "big"):
            chunk = sock.recv(4096)
            assert chunk, data
            data += chunk
    assert data[3] == 4, data  # a SETTINGS frame
    body = data[9:9 + int.from_bytes(data[:3], "big")]
    return {int.from_bytes(body[i:i + 2], "big"): int.from_bytes(body[i + 2:i + 6], "big") for i in range(0, len(body), 6)}

@pytest.mark.integration
@pytest.mark.realinfra
def test_tls_edge_offers_neither_http3_nor_a_websocket_over_http2(tmp_path):
    """Neither would be bounded as intended. Caddy applies no read timeout to HTTP/3. A WebSocket inside an HTTP/2 stream
    is not hijacked, so read_body and max_size would cut it; browsers open one only when the server sends
    SETTINGS_ENABLE_CONNECT_PROTOCOL (0x8)."""
    local = tmp_path / "Caddyfile"  # the repo file with Caddy's own CA instead of ACME
    local.write_text(CADDYFILE.replace("{\n    email", "{\n    local_certs\n    skip_install_trust\n    email", 1),
                     encoding="utf-8")
    assert "local_certs" in local.read_text(encoding="utf-8")
    name, port = f"ws0312-tls-{secrets.token_hex(4)}", _free_port()
    env = {**ENV, "CADDY_API_SITE": "api.example.test", "CADDY_AUTH_SITE": "auth.example.test"}
    _start_caddy(name, local, env, [f"127.0.0.1:{port}:443"])
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                settings = _h2_settings(port, "api.example.test")
                break
            except OSError:
                assert time.monotonic() < deadline, "the TLS edge did not come up"
                time.sleep(1)
        assert settings.get(8, 0) == 0, settings
        assert _alt_svc(port, "api.example.test") is None
    finally:
        _docker("rm", "-f", name, check=False)
