"""The W1 environment of the e2e stack (MVP-039, WS-05.21 and WS-05.8): the fake LLM as Bedrock in dev and no LLM in
strict (D-04), auth rate limits for test traffic, a link base strict accepts, an edge that never calls a public CA, and
re-pages a test can wait for. Alert mails go to mailpit (WS-05.9).

Each test renders exactly the files the e2e fixture uses (``StackConfig.compose_files``); no container starts. The
renders hold generated secrets, so messages name services and variables, never values.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from deploy.env.compose_render import container_environment
from deploy.env.registry import load_registry
from solace_security.rate_limit import AUTH_ROUTE_LIMITS
from solace_testing.e2e import MVP_SERVICES, StackConfig, compose_config

REPO = Path(__file__).resolve().parents[2]
LLM_DEV = "infrastructure/test/compose/llm-dev.yml"
LLM_SERVICES = ("orchestrator-service", "safety-service", "therapy-service", "diagnosis-service", "personality-service")
DEV_ONLY_LLM_KEYS = ("BEDROCK_ENDPOINT_URL", "LLM_PORTKEY_API_KEY", "LLM_PORTKEY_GATEWAY_URL", "LLM_ANTHROPIC_API_KEY")
NO_LLM_KEYS = ("LLM_PORTKEY_API_KEY", "LLM_PORTKEY_GATEWAY_URL", "LLM_ANTHROPIC_API_KEY",
               "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
               "AWS_BEARER_TOKEN_BEDROCK")
AUTH_ROUTES = ("auth-login", "auth-register", "auth-refresh", "auth-verify", "auth-oauth", "auth-mfa")
STACKS = (("dev", "development"), ("strict", "staging"), ("strict", "production"))


@pytest.fixture(scope="module")
def render(tmp_path_factory):
    """``render(profile, environment)``: the rendered services of that stack, from a fresh generated env file."""
    cache: dict[tuple[str, str], dict] = {}

    def _render(profile: str, environment: str) -> dict:
        if (profile, environment) not in cache:
            run = tmp_path_factory.mktemp("e2e") / environment
            subprocess.run([sys.executable, "-m", "scripts.test.gen_e2e_env", "--profile", profile,  # noqa: S603
                            "--environment", environment, "--out", str(run)], cwd=REPO, check=True, capture_output=True,
                           timeout=300)
            config = StackConfig(profile, environment, run_dir=run)
            rendered = compose_config(config.compose_files, config.env_file)
            # what each process sees: a secret arrives as a file (IF-22), so NAME_FILE alone says nothing
            for name, spec in rendered["services"].items():
                spec["process_env"] = container_environment(rendered, name)
            cache[profile, environment] = rendered["services"]
        return cache[profile, environment]

    return _render


def _differs(env: dict, expected: dict) -> list[str]:
    """The names whose value is not the expected one."""
    return sorted(name for name, value in expected.items() if env.get(name) != value)


def _set(env: dict, names: tuple[str, ...]) -> list[str]:
    """The names (or their ``_FILE`` form) that hold a value."""
    return [key for name in names for key in (name, f"{name}_FILE") if env.get(key)]


def test_d04_dev_stacks_reach_the_fake_llm_as_bedrock(render):
    services = render("dev", "development")
    for svc in LLM_SERVICES:
        env = services[svc]["environment"]
        assert _differs(env, {"LLM_PROVIDER": "bedrock", "BEDROCK_ENDPOINT_URL": "http://fake-llm:8080",
                              "BEDROCK_MODEL_ID": "fake-llm-model", "LLM_PHI_EGRESS_APPROVED": "true"}) == [], svc
        assert _set(services[svc]["process_env"], NO_LLM_KEYS) == [], svc
        # the entry script refuses NAME beside NAME_FILE, also when NAME is empty: the service would not start
        assert not {"LLM_PORTKEY_API_KEY", "LLM_ANTHROPIC_API_KEY"} & set(env), svc


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_d04_strict_stacks_run_bedrock_with_the_llm_off_and_no_override(render, environment):
    services = render("strict", environment)
    for svc in LLM_SERVICES:
        env = services[svc]["environment"]
        assert _differs(env, {"LLM_PROVIDER": "bedrock", "LLM_PHI_EGRESS_APPROVED": "false"}) == [], svc
        assert _set(env, NO_LLM_KEYS) == _set(services[svc]["process_env"], NO_LLM_KEYS) == [], svc
    # the prod file removes the dev-only names; the overlay must not bring one back, not even empty
    returned = {svc: sorted({*DEV_ONLY_LLM_KEYS} & set(services[svc]["environment"])) for svc in MVP_SERVICES}
    assert {svc: names for svc, names in returned.items() if names} == {}


def test_d04_the_dev_llm_fragment_is_never_part_of_a_strict_stack():
    def files(profile: str, environment: str) -> list[str]:
        return [Path(f).relative_to(REPO).as_posix() for f in StackConfig(profile, environment).compose_files]

    assert files("dev", "development")[-1] == LLM_DEV          # last, so it wins over the overlay
    assert LLM_DEV not in files("strict", "staging") + files("strict", "production")


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_039_auth_buckets_are_raised_for_test_traffic(render, profile, environment):
    services = render(profile, environment)
    assert set(AUTH_ROUTES) <= set(AUTH_ROUTE_LIMITS)         # an unknown route name stops the boot
    for svc in MVP_SERVICES:
        overrides = json.loads(services[svc]["environment"]["RATE_LIMIT_OVERRIDES_JSON"])
        assert set(overrides) == set(AUTH_ROUTES), svc        # the auth buckets only: no other limit is loosened
        assert all(limit >= 500 for limit in overrides.values()), svc


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_035_account_links_use_the_harness_link_base(render, profile, environment):
    """user-service refuses a local link base in strict (WS-14.6); the harness reads these links from mailpit."""
    services = render(profile, environment)
    assert services["user-service"]["environment"]["USER_SERVICE_FRONTEND_URL"] == "http://app.e2e.invalid"
    assert [s for s in MVP_SERVICES if s != "user-service" and "USER_SERVICE_FRONTEND_URL" in services[s]["environment"]] == []


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_039_the_edge_never_asks_a_public_ca_for_a_certificate(render, profile, environment):
    """Caddy uses ACME for every site host that a public CA could sign; ``.localhost`` names get its internal CA."""
    env = render(profile, environment)["caddy"]["environment"]
    assert env["DOMAIN"].endswith(".localhost") or env["DOMAIN"] == "localhost"
    for site in ("CADDY_API_SITE", "CADDY_AUTH_SITE"):         # plain-HTTP port sites: no host, so no certificate
        assert urlsplit(f"//{env[site]}").hostname is None, site


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_039_only_the_repage_delay_is_shortened_for_the_crisis_suites(render, profile, environment):
    """IF-09, D-06: a test can wait 30 s for a re-page; the 15 minute window and the budget stay as deployed."""
    env = render(profile, environment)["notification-service"]["environment"]
    assert _differs(env, {"NOTIFICATION_REPAGE_AFTER_SECONDS": "30", "NOTIFICATION_ALERT_COALESCE_SECONDS": "900",
                          "NOTIFICATION_MAX_REPAGES": "3"}) == []


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_039_alert_mails_go_to_the_ops_mailbox_in_mailpit(render, profile, environment):
    services = render(profile, environment)
    alertmanager, strict = services["alertmanager"], profile == "strict"
    env = alertmanager["environment"]
    # strict: STARTTLS checked against the per-run CA, as deployed. dev: mailpit offers no TLS
    assert _differs(env, {"ALERTMANAGER_EMAIL_TO": "ops-alerts@test.invalid", "ALERTMANAGER_EMAIL_FROM": "alerts@test.invalid",
                          "ALERTMANAGER_SMTP_SMARTHOST": "mailpit:1025", "ALERTMANAGER_SMTP_USERNAME": "",
                          "ALERTMANAGER_SMTP_REQUIRE_TLS": "true" if strict else "false",
                          "SSL_CERT_FILE": "/run/secrets/e2e-ca.crt" if strict else ""}) == []
    assert [s["source"] for s in alertmanager["secrets"]] == ["e2e-ca.crt"]
    assert set(alertmanager["networks"]) & set(services["mailpit"]["networks"]) & set(services["prometheus"]["networks"])
    assert not alertmanager.get("ports") and not alertmanager.get("container_name")
    assert alertmanager["image"].startswith("prom/alertmanager:")


# required in strict only: the dev mailpit offers no login, and dev signs HS256, so it has no signing key and no keyset
STRICT_ONLY = {"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD", "AUTH_PRIVATE_KEY_PEM", "AUTH_PUBLIC_KEYS_JSON",
               "AUTH_ACTIVE_KID", "SERVICE_TOKEN_PRIVATE_KEY_PEM", "SERVICE_TOKEN_PUBLIC_KEYS_JSON"}


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_349_every_required_secret_of_the_run_reaches_its_readers(render, profile, environment):
    """The generator's two forms (values in dev, files in strict) both end in the file each container loads."""
    services, seen = render(profile, environment), 0
    empty = []
    for row in load_registry():
        if not (row.secret and row.source and row.required_in_strict) or row.retired:
            continue
        for svc in set(row.services) & set(services):
            seen += 1
            if bool(services[svc]["process_env"].get(row.name)) != (profile == "strict" or row.name not in STRICT_ONLY):
                empty.append((svc, row.name))
    assert seen > 80 and empty == []
    for svc in MVP_SERVICES:
        env = services[svc]["process_env"]
        assert env["REDIS_URL"] == f"redis://:{services['redis']['process_env']['REDIS_PASSWORD']}@redis:6379/0", svc
        assert env["POSTGRES_PASSWORD"] == services["postgres"]["process_env"]["SOLACE_APP_PASSWORD"], svc


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_039_no_service_of_the_stack_has_a_fixed_name_or_a_public_port(render, profile, environment):
    """The resets of the overlay still work with the alert files in the list."""
    services = render(profile, environment)
    ports = [(name, p) for name, spec in services.items() for p in spec.get("ports") or []]
    assert {name for name, _ in ports} == {"caddy", "mailpit", "fake-llm", "loki"}   # loki: loki-e2e.yml (WS-04.14)
    assert all(p.get("host_ip") == "127.0.0.1" and not p.get("published") for _, p in ports)
    assert [name for name, spec in services.items() if spec.get("container_name")] == []


@pytest.mark.parametrize(("profile", "environment"), STACKS)
def test_mvp_037_only_a_strict_stack_is_backed_up_and_into_its_own_run_dir(render, profile, environment):
    """WS-05.17: a dev run neither builds nor starts the agent. The on-demand containers are never part of an ``up``."""
    services = render(profile, environment)
    assert not {"backup", "pg-restore"} & set(services)
    assert ("pg-backup" in services) is (profile == "strict")
    if profile == "strict":
        [target] = [v["source"] for v in services["pg-backup"]["volumes"] if v["target"] == "/backup-target"]
        assert Path(target).name == "backup-target" and (Path(target).parent / "e2e.env").is_file()
        assert services["pg-backup"]["environment"]["ENVIRONMENT"] == environment
        assert not services["pg-backup"]["environment"].get("BACKUP_S3_URI")     # no run writes to a bucket
