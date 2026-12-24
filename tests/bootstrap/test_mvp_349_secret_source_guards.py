"""MVP-349 (guard half): strict boots reject committed dev secrets, placeholders, low-entropy values and
secrets that did not come from a NAME_FILE."""
import base64
import os
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

from deploy.env.registry import (
    APP_SERVICES,
    load_registry,
    secret_values_for_render,
)
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime import bootstrap as bs
from solace_security import production_guards as pg
from solace_security.production_guards import ProductionGuards, ProductionSecurityError
from solace_testing.realinfra import load_compose_yaml

REPO = Path(__file__).resolve().parents[2]
KNOWN_DEV = ["dev-jwt-secret-key-minimum-32-chars", "dev-encryption-key-32-characters",
             "8kTaL3nRf9xQpZmVwYdE7gHjKbNcSuW2A5iO0tP4rXs=", "3mBvN7xRtYfW0pLqKjH8dS5gC2eA9iZuO6wTrXnMaQs=",
             "solace_dev_password", "solace-dev-key-change-in-production",
             "your-secure-jwt-secret-key-minimum-32-characters", "your-secure-auth-secret-key-32-chars",
             "your-secure-database-password",
             # the defaults of WS-03.2, 03.3, 03.5, 04.8 and 04.10, and placeholders of .env.example and user-service
             "solace_app_dev_only", "solace_migrator_dev_only", "solace_superuser_dev_only", "solace_redis_dev_only",
             "dev-only-insecure-key-32-bytes!!", "dev-only-insecure-search-hash-salt",
             "dev-only-insecure-audit-chain-hmac-key", "your-secure-encryption-key-32-chars",
             "your-secret-key-change-in-production-32-chars",
             "$2a$14$/Jn6FNBQkYv/3QutdDyzjeg3AhRwCVGXSzsk.okBdnbT06rOAApZ6"]
# MVP-349, review round 1: other literals this repository has published, now or in an earlier commit, under the name of
# a key, salt or password. All of them pass both entropy floors, so only their digest refuses them.
PUBLISHED_LITERALS = [
    # ci.yml of earlier commits
    "ci-test-secret-key-minimum-32-characters-long",
    "ci-test-secret-key-minimum-32-characters-long!!",
    "ci-test-encryption-key-32-chars-long",
    "ci-test-encrypt-key-exactly-32ch",
    "ci-test-service-secret-for-auth-32chars!!",
    # documentation and plans, also of earlier commits
    "your-secret-key-change-in-production",
    "a-real-strong-jwt-secret-key-456",
    "dev-only-insecure-key-32-bytes!",
    "dev-only-insecure-key-32bytes!!",
    "mvp-314-test-secret-key-32-bytes-long!",
    "synthetic-salt-for-tests-only-32b",
    "test_mvp_secret_key_for_development_only_minimum_32_characters_long",
    # keys, salts and passwords of the tests
    "another-salt-for-tests-987654321",
    "attacker-controlled-secret-not-ours-32byte",
    "first-secret-key-32-bytes-long!!",
    "phi-jsonb-roundtrip-salt-32-bytes!!",
    "raw-key-for-tests-of-32-bytes!!!",
    "raw_key_for_tests_of_32_bytes_ok",
    "search-salt-for-tests-0123456789",
    "second-secret-key-32bytes-long!!",
    "secret-key-a-that-is-at-least-32-bytes",
    "secret-key-b-that-is-at-least-32-bytes",
    "shared-symmetric-secret-32-bytes-long!!",
    "synthetic-audit-key-that-is-long-enough-0123456789",
    "synthetic-contract-test-secret-0123456789abcdef",
    "Synthetic-Pg-Passw0rd-9f3b7c1d",
    "Synthetic-raw-key-0123456789-abc",
    "synthetic-search-salt-for-tests-only",
    "synthetic-shared-secret-of-32-bytes!",
    "synthetic-signing-key-for-tests-0123456789",
    "synthetic-test-key-of-48-characters-0123456789ab",
    "test_db_credential_for_pytest_only",
    "test-hmac-key-32-bytes-exact-len!",
    "test-jwt-secret-key-0123456789abcdef",
    "test-master-key-32-bytes-long!!!",
    "test-middleware-secret-key-32-bytes-long!!",
    "test-secret-key-32-bytes-long!!!",
    "test-secret-key-for-guc-context-only-32b",
    "test-secret-key-for-jwt-testing-only",
    "test-secret-key-for-mvp-309-at-least-32-chars",
    "test-secret-key-for-refresh-rotation-32b",
    "test_secret_key_for_pytest_only_not_for_production_use_minimum_32_chars",
    "unit-test-key-that-is-long-enough-0123456789",
    "unit-test-search-salt-0123456789abcdef",
    "SYNTHETIC-AGE-PRIVATE-KEY-0001",
    "synthetic-malformed-key-value",
    "abcdefghijklmnopqrstuvwxyz01234é",
]
# The generated FERNET_* and field-encryption keys of an earlier ci.yml and conftest.py, as digests: no reason to repeat them.
PUBLISHED_RANDOM_KEY_SHA256 = {
    "60500c292ae140aed01e4fc1af4258c42044274ffccbe834fbb4b5f02ede8d04",
    "8024687890fe5a3df5276bd87518a90f76ab986a3e1156506fbf190fb550a310",
    "97558a95d61ddef6866d5ad2aba302c05a6f16d7283614af448a9ad81e71096c",
    "a00a155e5ad0a392056a5fcbdc1c3b3d1778c97ce97403bd718784ba0eff4867",
    "c49a2c9d7311ff573d7c078b333212c481a4d33fe4ecbb0f8f642f2c514f01eb",
}
DEV_MASTER_KEY = b"dev-only-insecure-key-32-bytes!!"
ALL_REQUIRED = bs.required_secrets_for(ServiceRuntimeSpec(
    service_name="therapy-service", environment="production", uses_postgres=True, uses_redis=True, handles_phi=True,
    audited=True))


@pytest.fixture
def strict_files(monkeypatch, strict_secrets):
    monkeypatch.setenv("ENVIRONMENT", "production")
    for name in strict_secrets:
        if name not in ("POSTGRES_USER", "POSTGRES_SSL_MODE"):
            monkeypatch.setenv(f"{name}_FILE", f"/run/secrets/{name}")
    return strict_secrets


def _violations(required=None):
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.validate_environment(required_vars=required)
    return exc.value.violations


def _deliver(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    monkeypatch.setenv(f"{name}_FILE", f"/run/secrets/{name}")


def test_file_delivered_random_secrets_pass(strict_files):
    ProductionGuards.validate_environment()


@pytest.mark.parametrize("value", KNOWN_DEV)
def test_known_dev_values_are_rejected(monkeypatch, strict_files, value):
    monkeypatch.setenv("AUTH_SECRET_KEY", value)
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.validate_environment()
    assert "AUTH_SECRET_KEY matches a known development value" in exc.value.violations
    assert value not in str(exc.value)


@pytest.mark.parametrize("value", PUBLISHED_LITERALS)
def test_a_literal_published_in_the_tests_ci_or_docs_is_rejected(monkeypatch, strict_files, value):
    """Each has 32 characters or so and passes the entropy floors: only its digest stops a public signing key."""
    monkeypatch.setenv("AUTH_SECRET_KEY", value)
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.validate_environment()
    assert exc.value.violations == ["AUTH_SECRET_KEY matches a known development value"]
    assert value not in str(exc.value)


def test_the_generated_keys_of_the_earlier_ci_are_known():
    assert PUBLISHED_RANDOM_KEY_SHA256 <= pg.KNOWN_DEV_VALUE_SHA256


@pytest.mark.parametrize("change", [lambda v: f" {v}\n", str.upper, str.title], ids=["whitespace", "upper", "title"])
def test_a_known_value_is_found_in_any_case_and_with_stray_whitespace(monkeypatch, strict_files, change):
    monkeypatch.setenv("AUTH_SECRET_KEY", change("solace-dev-key-change-in-production"))
    assert "AUTH_SECRET_KEY matches a known development value" in _violations()


@pytest.mark.parametrize("value", [DEV_MASTER_KEY.hex(), DEV_MASTER_KEY.hex().upper(),
                                   "base64:" + base64.b64encode(DEV_MASTER_KEY).decode()], ids=["hex", "HEX", "base64"])
def test_the_dev_master_key_is_known_in_the_two_strict_formats(monkeypatch, strict_files, value):
    """The same 32 bytes, so the guard's own hint about the format must not be a way around it."""
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", value)
    assert _violations() == ["ENCRYPTION_MASTER_KEY matches a known development value"]


def test_low_entropy_is_rejected(monkeypatch, strict_files):
    monkeypatch.setenv("AUTH_SECRET_KEY", "a" * 48)
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.validate_environment()
    assert "AUTH_SECRET_KEY has insufficient entropy" in exc.value.violations


@pytest.mark.parametrize("value", ["abcdefg" * 8, "abcdefghijklmnop"],
                         ids=["2.8-bits-per-character", "64-bits-in-total"])
def test_each_of_the_two_floors_rejects_alone(monkeypatch, strict_files, value):
    monkeypatch.setenv("AUTH_SECRET_KEY", value)
    assert _violations() == ["AUTH_SECRET_KEY has insufficient entropy"]


def test_plain_env_secret_is_rejected_in_strict(monkeypatch, strict_files):
    monkeypatch.delenv("AUTH_SECRET_KEY_FILE")
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.validate_environment()
    assert "AUTH_SECRET_KEY must be supplied through AUTH_SECRET_KEY_FILE in strict environments" in exc.value.violations


def test_a_known_value_in_the_plain_environment_is_reported_as_both(monkeypatch, strict_files):
    monkeypatch.delenv("AUTH_SECRET_KEY_FILE")
    monkeypatch.setenv("AUTH_SECRET_KEY", "solace-dev-key-change-in-production")
    assert _violations() == ["AUTH_SECRET_KEY matches a known development value",
                             "AUTH_SECRET_KEY must be supplied through AUTH_SECRET_KEY_FILE in strict environments"]


@pytest.mark.parametrize("value", ["", " \n"])
def test_a_blank_file_is_reported_once(monkeypatch, strict_files, value):
    monkeypatch.setenv("AUTH_SECRET_KEY", value)
    [violation] = _violations()
    assert violation.startswith("AUTH_SECRET_KEY is not set")


@pytest.mark.parametrize("path", ["", "  "])
def test_a_blank_file_name_is_no_provenance(monkeypatch, strict_files, path):
    monkeypatch.setenv("AUTH_SECRET_KEY_FILE", path)
    assert _violations() == ["AUTH_SECRET_KEY must be supplied through AUTH_SECRET_KEY_FILE in strict environments"]


@pytest.mark.parametrize("env", ["staging", "production"])
def test_the_startup_guard_asks_for_files_of_the_services_own_names(monkeypatch, strict_files, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("AUDIT_HMAC_KEY", secrets.token_urlsafe(48))
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.assert_startup(env, required_vars=("AUTH_SECRET_KEY", "AUDIT_HMAC_KEY"))
    assert exc.value.violations == ["AUDIT_HMAC_KEY must be supplied through AUDIT_HMAC_KEY_FILE in strict environments"]


def test_dev_skips_source_checks(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("AUTH_SECRET_KEY", "dev-jwt-secret-key-minimum-32-chars")
    ProductionGuards.validate_environment()


# --- the known values: every secret that arrives by file, not only the required ones -----------------------------


def _dev_defaults():
    return sorted({(v.name, v.dev_default) for v in load_registry() if v.secret and v.dev_default})


@pytest.mark.parametrize("name,value", _dev_defaults(), ids=lambda v: v if v.isupper() else "")
def test_every_dev_default_of_the_registry_is_refused_under_its_own_name(monkeypatch, strict_files, name, value):
    _deliver(monkeypatch, name, value)
    violations = _violations()
    assert f"{name} matches a known development value" in violations
    assert value not in str(violations)


def test_a_known_password_is_found_inside_a_url(monkeypatch, strict_files):
    _deliver(monkeypatch, "SAFETY_REPO_POSTGRES_DSN",
             "postgresql+asyncpg://solace_app:solace%5Fapp_dev_only@db.internal:5432/other")
    assert _violations() == ["SAFETY_REPO_POSTGRES_DSN matches a known development value"]


def test_a_url_that_does_not_parse_is_no_crash(monkeypatch, strict_files):
    _deliver(monkeypatch, "SAFETY_REPO_POSTGRES_DSN", "postgresql://[synthetic")
    ProductionGuards.validate_environment()


def test_optional_and_foreign_file_names_do_not_block_a_start(monkeypatch, strict_files):
    _deliver(monkeypatch, "SMS_AUTH_TOKEN", "")                                 # off: an empty file
    _deliver(monkeypatch, "EMAIL_SMTP_USERNAME", "apikey")                      # a login name has no entropy floor
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")   # no SSL_CERT beside it
    monkeypatch.setenv("LLM_DEFAULT", "solace-dev-key-change-in-production")    # no file: not a delivered secret
    ProductionGuards.validate_environment()


def test_a_value_that_is_no_utf8_is_checked_and_not_quoted(monkeypatch, strict_files):
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic" + "\udcff" * 40)
    assert _violations() == ["AUTH_SECRET_KEY has insufficient entropy"]


def test_the_module_stores_digests_and_not_the_new_literals():
    assert isinstance(pg.KNOWN_DEV_VALUE_SHA256, frozenset)
    assert all(len(d) == 64 and int(d, 16) for d in pg.KNOWN_DEV_VALUE_SHA256)
    text = Path(pg.__file__).read_text(encoding="utf-8")
    fernet = [v for v in KNOWN_DEV if v.endswith("=")]
    assert len(fernet) == 2 and not any(v in text for v in fernet)


# --- entropy ------------------------------------------------------------------------------------------------------


def _redis(monkeypatch, password):
    _deliver(monkeypatch, "REDIS_URL", f"redis://:{password}@redis:6379/0")
    return ("REDIS_URL",)


def test_redis_url_is_measured_by_its_password(monkeypatch, strict_files):
    """The fixed text of the URL would lift every password over the floor."""
    [violation] = _violations(_redis(monkeypatch, "Synthetic1234567"))   # 16 characters pass the format check alone
    assert violation.startswith("REDIS_URL has insufficient entropy") and "32 characters" in violation
    assert "Synthetic" not in violation
    ProductionGuards.validate_environment(required_vars=_redis(monkeypatch, secrets.token_urlsafe(24)))


def test_generated_values_of_every_registry_format_pass():
    """Never flaky at a deploy: a refused random value would keep the service down."""
    guards = ProductionGuards
    for _ in range(200):
        for value in (secrets.token_urlsafe(24), secrets.token_urlsafe(32), secrets.token_urlsafe(48),
                      secrets.token_hex(32), base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()):
            assert guards._has_enough_entropy(value)


def test_an_unlucky_generated_password_passes():
    """token_urlsafe(24) holds 192 random bits, but Shannon's estimate undercounts so short a text: one generated
    password in about 6000 measures less than 128 bits. This shape (14 distinct symbols) measures 121."""
    assert ProductionGuards._has_enough_entropy("AAABBBCCCDDDEEFFGGHHIIJJKKLLMMNN")
    assert not ProductionGuards._has_enough_entropy(secrets.token_urlsafe(16))


# --- the chain from the file to the guard --------------------------------------------------------------------------


def _boot(tmp_path, values, *, plain=()):
    """docker/entrypoint.sh loads the files, then the real guard runs, as in a strict container."""
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(REPO / "src"), "ENVIRONMENT": "production",
           "POSTGRES_USER": "solace_app", "POSTGRES_SSL_MODE": "verify-full"}
    for name, value in values.items():
        if name in plain:
            env[name] = value
            continue
        (tmp_path / name).write_text(value + "\n", encoding="utf-8")
        env[f"{name}_FILE"] = str(tmp_path / name)
    code = ("from solace_security.production_guards import ProductionGuards, ProductionSecurityError\n"
            "try:\n"
            f"    ProductionGuards.assert_startup('production', required_vars={ALL_REQUIRED!r})\n"
            "except ProductionSecurityError as exc:\n"
            "    raise SystemExit('VIOLATIONS ' + '|'.join(exc.violations))\n")
    return subprocess.run(["sh", str(REPO / "docker/entrypoint.sh"), sys.executable, "-c", code],  # noqa: S603, S607 (fixed)
                          env=env, capture_output=True, text=True, timeout=120, check=False)


def test_generated_strict_files_pass_through_the_entry_script(tmp_path):
    rendered = secret_values_for_render(load_registry(), "strict")
    values = {name: rendered[name] for name in (*ALL_REQUIRED, "FERNET_TOKEN_KEY", "EMAIL_SMTP_PASSWORD")}
    run = _boot(tmp_path, values)
    assert run.returncode == 0, run.stderr
    run = _boot(tmp_path, values, plain=("POSTGRES_PASSWORD",))
    assert run.returncode == 1
    assert run.stderr.splitlines()[-1] == (
        "VIOLATIONS POSTGRES_PASSWORD must be supplied through POSTGRES_PASSWORD_FILE in strict environments")
    assert not any(value in run.stdout + run.stderr for value in values.values())


@pytest.mark.parametrize("service", sorted(APP_SERVICES))
def test_compose_delivers_every_required_secret_by_file(service):
    """Without this a strict stack would not start at all."""
    base = load_compose_yaml((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"][service]
    strict = load_compose_yaml((REPO / "docker-compose.prod.yml").read_text(encoding="utf-8"))["services"][service]
    for name in ALL_REQUIRED:
        assert base["environment"][f"{name}_FILE"] == f"/run/secrets/{name}"
        assert f"{name}_FILE" not in strict["environment"] and name not in strict["environment"]
