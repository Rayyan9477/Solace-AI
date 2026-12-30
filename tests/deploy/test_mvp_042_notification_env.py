"""MVP-042: strict notification-service gets a real SMTP relay with TLS and a fallback mailbox, never the dev mailhog;
flags are overridable; .env.example names what the code reads; clinicians' acknowledgement links route to notification."""
import json, re
import pytest
from deploy.env.compose_render import ComposeRenderError
from deploy.env.registry import APP_SERVICES
from tests.deploy.conftest import REPO

def _notif(r):
    return r.container_env("notification-service")

def test_strict_smtp_comes_from_the_operator(render):
    r = render("strict")
    env = _notif(r)
    assert env["EMAIL_SMTP_HOST"] == r.env["EMAIL_SMTP_HOST"] and env["EMAIL_SMTP_HOST"] != "mailhog"
    assert env["EMAIL_SMTP_TLS_MODE"] in ("starttls", "tls")
    assert env["NOTIFICATION_FALLBACK_ONCALL_EMAIL"] == r.env["NOTIFICATION_FALLBACK_ONCALL_EMAIL"]

@pytest.mark.parametrize("source", ["EMAIL_SMTP_HOST", "EMAIL_FROM_EMAIL", "NOTIFICATION_FALLBACK_ONCALL_EMAIL"])
def test_strict_render_requires_delivery_settings(render, source):
    with pytest.raises(ComposeRenderError, match=source):
        render("strict", drop=[source])

def test_sms_flag_is_overridable(render):
    assert _notif(render("strict", overrides={"SMS_ENABLED": "true"}))["SMS_ENABLED"] == "true"

def test_ack_links_point_at_the_api_site(render):
    r = render("strict")
    assert _notif(r)["NOTIFICATION_ACK_BASE_URL"] == f"https://api.{r.env['DOMAIN']}"

def test_events_enabled_on_every_app_service(render):
    r = render("strict")
    assert all(r.services[s]["environment"]["EVENTS_ENABLED"] == "true" for s in APP_SERVICES)

def test_env_example_names_what_the_code_reads():
    keys = {l.split("=", 1)[0] for l in (REPO / ".env.example").read_text(encoding="utf-8").splitlines() if "=" in l and not l.startswith("#")}
    assert {"EMAIL_SMTP_HOST", "EMAIL_SMTP_TLS_MODE", "EMAIL_FROM_EMAIL", "NOTIFICATION_FALLBACK_ONCALL_EMAIL"} <= keys
    assert not keys & {"SMTP_HOST", "SMTP_PORT", "EMAIL_FROM", "TWILIO_ACCOUNT_SID", "FCM_PROJECT_ID"}

def test_caddyfile_routes_crisis_acknowledgements_to_notification():
    text = (REPO / "Caddyfile").read_text(encoding="utf-8")
    assert "@crisis_alerts path /api/v1/notifications/crisis-alerts /api/v1/notifications/crisis-alerts/*\n" in text
    block = re.search(r"route @crisis_alerts\s*\{(.*?)\n    \}\s*\n", text, re.S).group(1)
    assert "reverse_proxy notification-service:8003" in block and "health_uri /live" in block
    # the matcher takes any case and a path that is not clean, the limiter of the service only this spelling (WS-13.F11)
    assert block.index("respond @other_spelling 404") < block.index("reverse_proxy")
    assert "@other_spelling not vars_regexp {path} ^/api/v1/notifications/crisis-alerts(/|$)\n" in block

def test_the_edge_can_carry_the_refusals_that_the_limiter_holds(render):
    """Caddy keeps each of them open until the service answers, also when the client has left (WS-13.F11)."""
    from solace_security.rate_limit import _MAX_HELD_BODY_BYTES, MAX_HELD_ANSWERS

    caddy = render("strict").services["caddy"]
    limit, soft = int(caddy["deploy"]["resources"]["limits"]["memory"]), caddy["environment"]["GOMEMLIMIT"]
    assert soft.endswith("MiB") and MAX_HELD_ANSWERS * 250_000 < int(soft[:-3]) * 1024**2 < 0.85 * limit
    # a longer body is not held, so none may reach the service
    text = (REPO / "Caddyfile").read_text(encoding="utf-8").split("route @crisis_alerts {", 1)[1]
    assert re.search(r"request_body \{\s+max_size (\d+)KiB\s+\}\n.*reverse_proxy notification", text, re.S)[1] == str(_MAX_HELD_BODY_BYTES // 1024)

def test_prometheus_mounts_the_rules_directory(render):
    vols = render("dev").services["prometheus"]["volumes"]
    assert any(v["target"] == "/etc/prometheus" and v["source"].replace("\\", "/").endswith("infrastructure/prometheus") for v in vols)

@pytest.mark.integration
@pytest.mark.realinfra
def test_adapted_ack_route_precedes_the_orchestrator(caddy_adapt):
    text = json.dumps(caddy_adapt({"CADDY_API_SITE": "http://api.example.test", "CADDY_AUTH_SITE": "http://auth.example.test",
                                   "DOMAIN": "example.test", "CADDY_ADMIN_EMAIL": "ops@example.test",
                                   "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"}))
    assert text.index('"/api/v1/notifications/crisis-alerts/*"') < text.index('"orchestrator-service:8000"')

# --- WS-03.6 additions ------------------------------------------------------------------------------
import http.client  # noqa: E402,I001  (below the brief's verbatim block)
import secrets  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from deploy.env.registry import synthetic_values  # noqa: E402
from tests.deploy.conftest import CADDY_IMAGE, _free_port  # noqa: E402

NOTIFICATION_NAMES = {"EMAIL_ENABLED", "EMAIL_SMTP_HOST", "EMAIL_SMTP_PORT", "EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD",
                      "EMAIL_SMTP_TLS_MODE", "EMAIL_FROM_EMAIL", "EMAIL_FROM_NAME", "NOTIFICATION_FALLBACK_ONCALL_EMAIL",
                      "NOTIFICATION_ALERT_COALESCE_SECONDS", "NOTIFICATION_REPAGE_AFTER_SECONDS", "NOTIFICATION_MAX_REPAGES",
                      "NOTIFICATION_ACK_BASE_URL", "SMS_ENABLED", "SMS_PROVIDER_URL", "SMS_ACCOUNT_SID", "SMS_AUTH_TOKEN",
                      "SMS_FROM_NUMBER", "PUSH_ENABLED"}

def test_dev_delivery_defaults_are_the_local_sink(render):
    env = _notif(render("dev"))
    assert sorted(NOTIFICATION_NAMES - set(env)) == []
    expected = {"EMAIL_ENABLED": "true", "EMAIL_SMTP_HOST": "mailhog", "EMAIL_SMTP_PORT": "1025", "EMAIL_SMTP_USERNAME": "",
                "EMAIL_SMTP_TLS_MODE": "none", "EMAIL_FROM_EMAIL": "alerts@localhost.invalid", "EMAIL_FROM_NAME": "Solace-AI",
                "NOTIFICATION_FALLBACK_ONCALL_EMAIL": "fallback-oncall@localhost.invalid",
                "NOTIFICATION_ACK_BASE_URL": "http://api.localhost:8088", "SMS_ENABLED": "false", "PUSH_ENABLED": "false"}
    assert {k: env[k] for k in expected} == expected

@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_paging_windows_are_the_if09_values(render, profile):
    env = _notif(render(profile))
    names = ("NOTIFICATION_ALERT_COALESCE_SECONDS", "NOTIFICATION_REPAGE_AFTER_SECONDS", "NOTIFICATION_MAX_REPAGES")
    assert [env.get(n) for n in names] == ["900", "900", "3"]

def test_strict_submission_defaults_are_port_587_with_starttls(render):
    env = _notif(render("strict"))
    names = ("EMAIL_ENABLED", "EMAIL_SMTP_PORT", "EMAIL_SMTP_TLS_MODE", "PUSH_ENABLED")
    assert [env.get(n) for n in names] == ["true", "587", "starttls", "false"]

@pytest.mark.parametrize("source", ["EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD"])
def test_strict_render_requires_the_smtp_credentials(render, source):
    # a secret is a file (MVP-349): nothing stands in for an absent one, so compose cannot start the service
    assert render("strict", drop=[source]).missing_secret_files() == [source]

# C-5 (W0 bug round): strict must refuse a paging channel that cannot send, or that sends without TLS
@pytest.mark.parametrize("override", [{"EMAIL_SMTP_TLS_MODE": "none"}, {"EMAIL_SMTP_TLS_MODE": "STARTTLS"},
                                      {"EMAIL_SMTP_TLS_MODE": "ssl"}, {"EMAIL_ENABLED": "false"}, {"EMAIL_ENABLED": "0"}],
                         ids=lambda o: "=".join(*o.items()))
@pytest.mark.parametrize("environment", ["staging", "production"])
def test_strict_refuses_a_paging_channel_without_tls_or_switched_off(render, environment, override):
    with pytest.raises(ComposeRenderError, match="strict-email-"):
        render("strict", environment=environment, overrides=override)

def test_strict_accepts_implicit_tls(render):
    env = _notif(render("strict", overrides={"EMAIL_SMTP_TLS_MODE": "tls", "EMAIL_SMTP_PORT": "465"}))
    assert (env.get("EMAIL_SMTP_TLS_MODE"), env.get("EMAIL_SMTP_PORT")) == ("tls", "465")

# Fix round 1 (CRITICAL-1): a port of the other TLS mode renders a relay that never answers the client's first
# bytes, so every page fails. The accepted pairs are the ports Amazon SES serves for each mode (D-12).
@pytest.mark.parametrize("mode,port", [("starttls", "25"), ("starttls", "587"), ("starttls", "2587"), ("tls", "465"), ("tls", "2465")])
@pytest.mark.parametrize("environment", ["staging", "production"])
def test_strict_accepts_every_port_that_fits_the_tls_mode(render, environment, mode, port):
    r = render("strict", environment=environment, overrides={"EMAIL_SMTP_TLS_MODE": mode, "EMAIL_SMTP_PORT": port})
    assert (_notif(r)["EMAIL_SMTP_TLS_MODE"], _notif(r)["EMAIL_SMTP_PORT"]) == (mode, port)

@pytest.mark.parametrize("override", [
    {"EMAIL_SMTP_TLS_MODE": "tls"},   # the port left at its 587 default
    {"EMAIL_SMTP_PORT": "465"},       # the mode left at its starttls default
    {"EMAIL_SMTP_PORT": "1025"},      # the dev sink's port, as .env.example writes it
    *({"EMAIL_SMTP_TLS_MODE": m, "EMAIL_SMTP_PORT": p} for m, p in (
        ("tls", "587"), ("tls", "2587"), ("tls", "25"), ("tls", "1025"), ("starttls", "465"), ("starttls", "2465"),
        ("starttls", "0587"), ("starttls", "0")))], ids=lambda o: "-".join(o.values()))
@pytest.mark.parametrize("environment", ["staging", "production"])
def test_strict_refuses_a_port_that_does_not_fit_the_tls_mode(render, environment, override):
    with pytest.raises(ComposeRenderError, match="strict-email-"):
        render("strict", environment=environment, overrides=override)

# Fix round 1 (SPEC-2, CRITICAL-2): an env file copied from .env.example must not satisfy a strict ${SOURCE:?...}
# guard with a dev placeholder. One source keeps a value: strict refuses ENVIRONMENT=development by name.
PREFILLED_ON_PURPOSE = {"ENVIRONMENT"}
OPERATOR_SOURCES = ("CADDY_ADMIN_EMAIL", "CORS_ALLOWED_ORIGINS", "DOMAIN", "EMAIL_FROM_EMAIL", "EMAIL_SMTP_HOST",
                    "NOTIFICATION_FALLBACK_ONCALL_EMAIL", "SOLACE_SECRETS_DIR", "USER_SERVICE_FRONTEND_URL")

def _env_example():
    lines = (REPO / ".env.example").read_text(encoding="utf-8").splitlines()
    return {k: v.strip("'") for k, v in (line.split("=", 1) for line in lines if line and not line.startswith("#"))}

def test_env_example_leaves_every_strict_operator_value_blank(registry):
    required = {v.source for v in registry if v.required_in_strict and v.source and not v.secret and not v.retired}
    assert set(OPERATOR_SOURCES) <= required
    example = _env_example()
    assert {s: example[s] for s in sorted(required - PREFILLED_ON_PURPOSE) if example[s]} == {}

@pytest.mark.parametrize("source", OPERATOR_SOURCES)
def test_strict_refuses_each_operator_line_left_as_env_example_wrote_it(render, source):
    with pytest.raises(ComposeRenderError, match=source):
        render("strict", overrides={source: _env_example()[source]})

@pytest.mark.parametrize("source", ["GOOGLE_OAUTH_REDIRECT_URI", "OAUTH_ALLOWED_REDIRECT_ORIGINS"])
def test_strict_refuses_the_oauth_lines_left_as_env_example_wrote_them(render, source):
    # required only once Google sign-in is on, so the registry does not mark them required_in_strict
    with pytest.raises(ComposeRenderError, match=source):
        render("strict", overrides={"GOOGLE_OAUTH_CLIENT_ID": "synthetic-client-id", source: _env_example()[source]})

def test_strict_refuses_an_env_file_copied_from_env_example(render, registry):
    # the operator filled the secrets, the environment name and a valid TLS mode and port, and nothing else
    secret = {v.source for v in registry if v.secret}
    copied = {k: v for k, v in _env_example().items() if k not in secret}
    copied.update(ENVIRONMENT="production", EMAIL_SMTP_TLS_MODE="starttls", EMAIL_SMTP_PORT="587")
    with pytest.raises(ComposeRenderError, match="must be set"):
        render("strict", overrides=copied)

def test_an_env_file_copied_from_env_example_still_renders_the_dev_defaults(render):
    # a blank line falls back to the committed dev default (${X:-default}), as on a fresh checkout
    bare, copied = render("dev", environment="development"), render("dev", environment="development", overrides=_env_example())
    changed = sorted((s, n) for s in bare.services for n, v in bare.container_env(s).items()
                     if copied.container_env(s).get(n) != v)
    assert changed == []

def test_strict_ack_link_ignores_an_env_override(render):
    # the link carries a one-time token: no env file may point it at another host or at plain http
    r = render("strict", overrides={"NOTIFICATION_ACK_BASE_URL": "http://evil.example.test"})
    assert _notif(r).get("NOTIFICATION_ACK_BASE_URL") == f"https://api.{r.env['DOMAIN']}"

def test_smtp_and_sms_credentials_are_secrets_without_a_committed_value(registry):
    names = {"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD", "SMS_AUTH_TOKEN", "ALERTMANAGER_SMTP_PASSWORD"}
    rows = {v.name: v for v in registry if v.name in names}
    assert set(rows) == names
    for name, row in rows.items():
        assert row.secret and (row.dev_default, row.strict_default, row.example) == (None, None, None), name

def test_alertmanager_rows_are_registered_for_ws_04_7(registry):
    rows = {v.name: v for v in registry if v.name.startswith("ALERTMANAGER_")}
    assert set(rows) == {"ALERTMANAGER_EMAIL_TO", "ALERTMANAGER_EMAIL_FROM", "ALERTMANAGER_SMTP_SMARTHOST",
                         "ALERTMANAGER_SMTP_USERNAME", "ALERTMANAGER_SMTP_PASSWORD", "ALERTMANAGER_SMTP_REQUIRE_TLS"}
    assert all(r.services == ("alertmanager",) and r.source == n for n, r in rows.items())
    assert {n for n, r in rows.items() if r.secret} == {"ALERTMANAGER_SMTP_PASSWORD"}
    assert {n for n, r in rows.items() if r.required_in_strict} == {"ALERTMANAGER_EMAIL_TO", "ALERTMANAGER_SMTP_SMARTHOST"}
    assert rows["ALERTMANAGER_SMTP_REQUIRE_TLS"].strict_default == "true"

def test_strict_examples_are_usable_values(registry):
    values = synthetic_values(registry, profile="strict", environment="production")
    for name in ("EMAIL_FROM_EMAIL", "NOTIFICATION_FALLBACK_ONCALL_EMAIL", "ALERTMANAGER_EMAIL_TO"):
        assert re.fullmatch(r"[a-z0-9.-]+@[a-z0-9.-]+\.invalid", values.get(name, "")), name   # reserved TLD: never a real mailbox
    assert values["EMAIL_SMTP_HOST"] == "email-smtp.us-east-1.amazonaws.com"                   # D-12
    assert re.fullmatch(r"[a-z0-9.-]+:\d+", values["ALERTMANAGER_SMTP_SMARTHOST"])
    assert values["USER_SERVICE_FRONTEND_URL"].startswith("https://")

# Rows other workstreams asked WS-03 to land for wave 1 or 2 (their "Cross-workstream requests" tables)
REQUESTED = {
    "orchestrator-service": {"ORCHESTRATOR_CRISIS_RESPONSE_BUDGET_SECONDS": "2.8", "ORCHESTRATOR_CHECKPOINT_TTL_DAYS": "30",
                             "ORCHESTRATOR_CHECKPOINT_JANITOR_INTERVAL_SECONDS": "3600", "ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS": "12"},
    "safety-service": {"CRISIS_WATCH_SECONDS": "1800", "LLM_ASSESSOR_TIMEOUT_SECONDS": "1.5",
                       "SAFETY_SERVICE_MAX_TRACKED_USERS": "10000", "SAFETY_SERVICE_STATE_TTL_SECONDS": "86400"},
    "therapy-service": {"THERAPY_SESSION_STORE_SESSION_TTL": "1209600", "THERAPY_SESSION_STORE_MAX_MESSAGES": "50",
                        "THERAPY_ORCHESTRATOR_MAX_PROCESSING_TIME_MS": "7000", "THERAPY_ORCHESTRATOR_CONTEXT_ASSEMBLY_TIMEOUT_MS": "1500"},
    "diagnosis-service": {"DIAGNOSIS_SERVICE_ENABLE_ANTI_SYCOPHANCY": "true",
                          "DIAGNOSIS_SESSION_STORE_SESSION_TTL": "86400", "DIAGNOSIS_SERVICE_CRISIS_WATCH_TURNS": "3",
                          "DIAGNOSIS_SERVICE_CRISIS_WATCH_SECONDS": "1800", "DIAGNOSIS_SESSION_STORE_MAX_MESSAGES": "50",
                          "DIAGNOSIS_SESSION_STORE_MAX_REASONING_STEPS": "8"},
}

@pytest.mark.parametrize("profile", ["dev", "strict"])
@pytest.mark.parametrize("service", sorted(REQUESTED))
def test_requested_settings_reach_their_service(render, profile, service):
    env = render(profile).services[service]["environment"]
    assert {k: env.get(k) for k in REQUESTED[service]} == REQUESTED[service]

def test_frontend_url_is_required_in_strict(render):
    # R-14-3: the base of verification and set-password links is never localhost in strict
    assert render("dev").services["user-service"]["environment"].get("USER_SERVICE_FRONTEND_URL") == "http://localhost:3000"
    r = render("strict")
    assert r.services["user-service"]["environment"]["USER_SERVICE_FRONTEND_URL"] == r.env["USER_SERVICE_FRONTEND_URL"]
    with pytest.raises(ComposeRenderError, match="USER_SERVICE_FRONTEND_URL"):
        render("strict", drop=["USER_SERVICE_FRONTEND_URL"])

@pytest.mark.parametrize("source", ["GOOGLE_OAUTH_REDIRECT_URI", "OAUTH_ALLOWED_REDIRECT_ORIGINS"])
def test_oauth_urls_are_required_in_strict_once_google_sign_in_is_on(render, source):
    # R-12 (WS-08): off without a client id, so strict needs neither; on with one, so strict needs both
    render("strict", drop=[source])
    with pytest.raises(ComposeRenderError, match=source):
        render("strict", overrides={"GOOGLE_OAUTH_CLIENT_ID": "synthetic-client-id"}, drop=[source])

@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_names_compose_must_not_set_are_registered_but_never_set(render, registry, profile):
    # RATE_LIMIT_OVERRIDES_JSON loosens the auth limits (test overlay only); SAFETY_ML_EXTRAS_ENABLED is development
    # only; diagnosis drops a timed-out turn's safety flags today, so its reasoning budget stays the code default
    names = {"RATE_LIMIT_OVERRIDES_JSON", "SAFETY_ML_EXTRAS_ENABLED", "DIAGNOSIS_SERVICE_MAX_REASONING_TIME_MS"}
    assert {v.name for v in registry if v.name in names and v.profiles == ()} == names
    r = render(profile, overrides={n: "set-by-operator" for n in names})
    assert [(s, n) for s in APP_SERVICES for n in names if n in r.services[s]["environment"]] == []

RETIRED = {"user-service": ("USER_DB_HOST", "USER_DB_PORT", "USER_DB_NAME", "USER_DB_USER"),
           "diagnosis-service": ("DIAGNOSIS_DB_HOST", "DIAGNOSIS_DB_PORT", "DIAGNOSIS_DB_NAME", "DIAGNOSIS_DB_USER"),
           "therapy-service": ("THERAPY_DB_HOST", "THERAPY_DB_PORT", "THERAPY_DB_DATABASE", "THERAPY_DB_USER",
                               "THERAPY_KAFKA_BOOTSTRAP_SERVERS"),
           "personality-service": ("PERSONALITY_DB_HOST", "PERSONALITY_DB_PORT", "PERSONALITY_DB_NAME", "PERSONALITY_DB_USER")}

def test_aliases_nobody_reads_are_retired_and_unset(render, registry):
    retired = {(s, v.name) for v in registry if v.retired for s in v.services}
    r = render("dev")
    for service, names in RETIRED.items():
        for name in names:
            assert (service, name) in retired and name not in r.services[service]["environment"], (service, name)

FAKE_CERTS = """
import pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
for name in ("postgres-ca.crt", "server.crt", "server.key"):
    (out / name).write_text("not key material", encoding="utf-8")
"""

@pytest.mark.parametrize("profile,environment", [("dev", "development"), ("strict", "staging"), ("strict", "production")])
def test_the_e2e_generator_covers_the_real_registry(registry, tmp_path, profile, environment):
    # R-21: every secret has a format rule and every operator value an example, so the e2e stack can start
    fake = tmp_path / "fake_certs.py"
    fake.write_text(FAKE_CERTS, encoding="utf-8")
    out = tmp_path / "run"
    proc = subprocess.run([sys.executable, "-m", "scripts.test.gen_e2e_env", "--profile", profile,  # noqa: S603
                           "--environment", environment, "--out", str(out), "--certs-cmd", f'"{sys.executable}" "{fake}"'],
                          cwd=REPO, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    names = {line.split("=", 1)[0] for line in (out / "e2e.env").read_text(encoding="utf-8").splitlines()
             if "=" in line and not line.startswith("#")}
    files = {p.name: p.read_text(encoding="utf-8") for p in (out / "secrets").iterdir()}
    secret = {v.source for v in registry if v.secret and v.source and not v.retired and "strict" in v.profiles}
    if profile == "strict":   # every secret is a file (IF-22), and the env file holds none of them
        assert secret <= set(files) and not secret & names
        names |= {n for n in secret if files[n]}
    else:
        assert not secret & set(files)
    # the client logs in only over STARTTLS: dev (plain mailpit) gets no SMTP credentials
    assert ("EMAIL_SMTP_USERNAME" in names, "EMAIL_SMTP_PASSWORD" in names) == ((profile == "strict"),) * 2
    assert "SMS_AUTH_TOKEN" not in names   # SMS stays off in the overlay: nothing may reach a real provider
    if profile == "strict":
        assert {v.source for v in registry if v.required_in_strict and v.source and not v.retired} <= names

def test_the_e2e_mail_sink_accepts_the_strict_login_only_over_starttls():
    # strict requires SMTP credentials, so the client logs in; a mailpit without AUTH would refuse every page
    import yaml
    from tests.deploy.test_env_contract import _ComposeLoader
    text = (REPO / "docker-compose.test.yml").read_text(encoding="utf-8")
    env = yaml.load(text, Loader=_ComposeLoader)["services"]["mailpit"]["environment"]  # noqa: S506 (a SafeLoader subclass)
    assert env.get("MP_SMTP_AUTH_ACCEPT_ANY") == env["MP_SMTP_REQUIRE_STARTTLS"] == "${E2E_SSL_CERT_FILE:+true}"

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("host,upstreams", [
    ("api.example.test", ["notification-service:8003", "user-service:8001", "orchestrator-service:8000"]),   # WS-13.F12: its sign-in
    ("auth.example.test", ["user-service:8001"])])
def test_adapted_sites_proxy_to_exactly_these_upstreams(caddy_adapt, host, upstreams):
    # Fix round 1 (SPEC-1): the whole ordered list, so an extra, missing or reordered upstream fails
    from tests.deploy.test_mvp_250_caddy_edge import API_SITE_ENV, _site_routes, _walk
    proxies = [n for n in _walk(_site_routes(caddy_adapt(API_SITE_ENV), host)) if n.get("handler") == "reverse_proxy"]
    assert [[u["dial"] for u in p["upstreams"]] for p in proxies] == [[u] for u in upstreams]
    for proxy in proxies:
        active = proxy["health_checks"]["active"]
        assert (active["uri"], active["passes"], active["fails"]) == ("/live", 1, 3)

EDGE_ENV = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088", "DOMAIN": "localhost",
            "CADDY_ADMIN_EMAIL": "dev-ops@example.invalid",
            "BASIC_AUTH_HASH": "$2a$14$Zkx19XLiW6VYouLHR5NmfOFU0z2GTNmpkT/5qqR7hx4IjWJPDhjvG"}

@pytest.mark.integration
@pytest.mark.realinfra
def test_running_edge_sends_only_crisis_alert_paths_to_notification():
    """The repo Caddyfile in the pinned image, with one named stub per upstream on a private network."""
    docker, tag = shutil.which("docker") or "docker", f"ws036-{secrets.token_hex(4)}"
    port, names = _free_port(), []

    def run(name, *args):
        names.append(f"{tag}-{name}")
        # S603: a docker argv list (no shell) built from the test's own literals
        subprocess.run([docker, "run", "-d", "--name", names[-1], "--network", tag, *args], check=True,  # noqa: S603
                       capture_output=True, timeout=120)

    def ask(host, path, method="GET"):
        # the path is sent as is: no client-side normalisation or re-encoding
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", f"{host}:8088")
            conn.endheaders()
            response = conn.getresponse()
            return response.status, response.read().decode("utf-8", "replace").strip()
        finally:
            conn.close()

    subprocess.run([docker, "network", "create", tag], check=True, capture_output=True, timeout=60)  # noqa: S603
    try:
        for upstream, listen in (("notification-service", 8003), ("orchestrator-service", 8000), ("user-service", 8001)):
            run(upstream, "--network-alias", upstream, CADDY_IMAGE, "caddy", "respond", "--listen", f":{listen}", upstream)
        env = [a for k, v in EDGE_ENV.items() for a in ("-e", f"{k}={v}")]
        run("edge", "-p", f"127.0.0.1:{port}:8088", "-v", f"{(REPO / 'Caddyfile').as_posix()}:/etc/caddy/Caddyfile:ro", *env, CADDY_IMAGE)
        deadline = time.monotonic() + 60
        while True:
            try:
                if ask("api.localhost", "/live")[0] == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            assert time.monotonic() < deadline, "the edge did not start"
            time.sleep(0.5)
        base = "/api/v1/notifications/crisis-alerts"
        for method, path in (("GET", base), ("GET", f"{base}/sign-in"), ("GET", f"{base}?status=open"), ("GET", f"{base}/ack/synthetic-token"), ("POST", f"{base}/ack/synthetic-token"),
                             ("POST", f"{base}/1/acknowledge"), ("POST", f"{base}/1/resolve")):
            assert ask("api.localhost", path, method) == (200, "notification-service"), (method, path)
        # the rest of the notification API (send mail, templates) is internal: the edge never sends it there
        for path in ("/api/v1/notifications/email", "/api/v1/notifications", f"{base}-x/1", f"{base}-x", f"{base}/../email",
                     f"{base}/%2e%2e/email", "/api/v1/orchestrator/chat"):
            assert ask("api.localhost", path) == (200, "orchestrator-service"), path
        assert ask("auth.localhost", f"{base}/ack/synthetic-token") == (200, "user-service")
        # the page of the clinicians signs in on its own site (WS-13.F12): these three, as POST and spelled like this
        auth = "/api/v1/auth"
        for path in (f"{auth}/login", f"{auth}/mfa/verify", f"{auth}/logout"):
            assert ask("api.localhost", path, "POST") == (200, "user-service"), path
            for method in ("GET", "PUT", "OPTIONS", "DELETE"):
                assert ask("api.localhost", path, method) == (200, "orchestrator-service"), (method, path)
            for other in (f"{path}/", f"{path}/x", f"{path}x", path.upper(), path.replace("auth", "Auth"), f"/{path}", f"/x/..{path}",
                          path.replace("auth/", "auth//")):
                assert ask("api.localhost", other, "POST") in ((200, "orchestrator-service"), (404, "")), other
            assert ask("api.localhost", f"{path}%0A", "POST")[0] == 400
        for path in ("register", "refresh", "revoke-token", "reauth", "password/forgot", "password/reset", "mfa/enroll/start",
                     "mfa/enroll/confirm", "mfa/recovery-codes", "oauth/google/exchange"):
            assert ask("api.localhost", f"{auth}/{path}", "POST") == (200, "orchestrator-service"), path
        assert ask("api.localhost", "/api/v1/users/me", "POST") == (200, "orchestrator-service")
        # the never-routed rules still come first on the acknowledgement route
        assert ask("api.localhost", f"{base}/ack/x%0A")[0] == ask("api.localhost", f"{base}%0A")[0] == 400
        for path in ("/metrics", f"{base}/../../internal/x", f"{base}/%2e%2e/%2e%2e/internal/x",
                     f"{base.upper()}/ack/x", base.replace("alerts", "Alerts"), f"/{base}/ack/x", f"/x/..{base}/ack/x"):
            assert ask("api.localhost", path)[0] == 404, path
    finally:
        for name in names:
            subprocess.run([docker, "rm", "-f", "-v", name], capture_output=True, timeout=60, check=False)  # noqa: S603
        subprocess.run([docker, "network", "rm", tag], capture_output=True, timeout=60, check=False)  # noqa: S603
