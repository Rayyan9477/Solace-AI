"""WS-12.13: the settings that nothing used are gone, and what still names one says so or does no harm.

A name leaves the contract with its row. The three data keys of user-service stay as ``retired`` rows: so the scan of an old
settings file still knows them as secrets, their published dev values stay refused, and no code may read them again.
"""
import re

import pytest

from deploy.env.registry import APP_SERVICES, file_secret_sources
from deploy.env.scan_env_file import blank_secrets, secret_names_in_env_file
from deploy.key_ids import KEY_MATERIAL
from tests.deploy.conftest import DEV_SECRETS_FILE, REPO
from tests.deploy.test_mvp_348_secrets_store import ENC, _content, _render, _store, check_encrypted

KEYS = ("FERNET_TOKEN_KEY", "FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY")
REDIS = ("USER_REDIS", "DIAGNOSIS_REDIS", "DIAGNOSIS_SESSION_REDIS", "THERAPY_REDIS", "THERAPY_SESSION_REDIS", "PERSONALITY_REDIS")
AGENTS = ("SAFETY", "THERAPY", "DIAGNOSIS", "PERSONALITY", "ASSESSMENT")
GONE = (
    "ORCHESTRATOR_TRUSTED_PROXY_HOPS", "ESCALATION_NOTIFICATION_SERVICE_URL", "CLINICIAN_REGISTRY_USER_SERVICE_URL",
    "THERAPY_CONTEXT_MEMORY_SERVICE_URL", "USER_SERVICE_NOTIFICATION_SERVICE_URL", "SERVICE_TREATMENT_SERVICE_URL",
    "SAFETY_KAFKA_ENABLED", "SAFETY_KAFKA_BOOTSTRAP_SERVERS", "SAFETY_EVENTS_KAFKA_BOOTSTRAP_SERVERS", "THERAPY_KAFKA_ENABLED",
    "KAFKA_ENABLED", "USER_KAFKA_ENABLE", "USER_KAFKA_BOOTSTRAP_SERVERS", "MEMORY_KAFKA_BOOTSTRAP_SERVERS",
    "CONSUMER_KAFKA_ENABLED", "CONSUMER_KAFKA_BOOTSTRAP_SERVERS",
    *(f"ORCHESTRATOR_{agent}_AGENT_SERVICE_URL" for agent in AGENTS),
    *(f"{service}_DB_PASSWORD" for service in ("USER", "DIAGNOSIS", "THERAPY", "PERSONALITY")),
    *(f"{prefix}_{part}" for prefix in REDIS for part in ("HOST", "PORT", "PASSWORD")),
)
NAMED = re.compile(rf"(?<![A-Z0-9_])(?:{'|'.join((*KEYS, *GONE))})(?:_FILE)?(?![A-Z0-9_])")
SETTERS = [*sorted(p.name for p in REPO.glob("docker-compose*.yml")), ".github/workflows/ci.yml", ".github/workflows/docs.yml",
           ".env.example", "scripts/test/gen_e2e_env.py", "deploy/key_ids.py"]


def test_the_contract_holds_none_of_them_and_no_mark_is_left(registry):
    assert len({*KEYS, *GONE}) == 46
    assert {v.name for v in registry} & set(GONE) == set()
    assert [v.name for v in registry if v.notes.startswith("Unused")] == []
    rows = [v for v in registry if v.name in KEYS]
    assert len(rows) == 3 and all(v.retired and v.secret and v.dev_default for v in rows)
    assert not set(KEYS) & {*KEY_MATERIAL, *file_secret_sources(registry)}


@pytest.mark.parametrize("name", SETTERS)
def test_no_file_that_sets_or_makes_a_value_names_one(name):
    assert sorted(set(NAMED.findall((REPO / name).read_text(encoding="utf-8")))) == []


@pytest.mark.parametrize("profile,fragments", [("dev", ()), ("dev", (DEV_SECRETS_FILE,)), ("strict", ())])
def test_no_service_gets_one_or_mounts_one(render, profile, fragments):
    r = render(profile, fragments=fragments)
    for service in APP_SERVICES:
        assert not (set(r.container_env(service)) | set(r.secret_mounts(service))) & {*KEYS, *GONE}, service


def test_the_installer_of_the_upstream_tools_is_gone():
    assert not (REPO / "deploy/sops/install_tools.sh").exists()


@pytest.mark.parametrize("path,name", [
    ("services/therapy_service/src/main.py", "OLD_EVENTS_FLAG"), ("services/therapy_service/src/main.py", "therapy_ignores_setting"),
    ("services/memory_service/src/config.py", "topic_prefix"), ("services/memory_service/src/events.py", "MEMORY_DLQ_TOPIC")])
def test_the_code_that_only_named_them_is_gone(path, name):
    assert name not in (REPO / path).read_text(encoding="utf-8")


# --- what is left over on a host ----------------------------------------------------------------------------------


def test_a_secrets_file_that_still_holds_one_renders_without_it_and_the_check_names_it(tmp_path, registry):
    values = _store()
    report = _render("production", tmp_path / "s", values | dict.fromkeys(KEYS, "left-over-synthetic-value"))
    assert not set(KEYS) & ({*report.names, *report.derived} | set(_content(tmp_path / "s")))
    assert b"left-over" not in b"".join(_content(tmp_path / "s").values())
    path = tmp_path / "staging.sops.yaml"
    path.write_text("".join(f"{name}: {ENC}\n" for name in (*values, *KEYS)), encoding="utf-8")
    problems = check_encrypted(path, registry)
    assert {f"{name}: is no secret of a strict environment" for name in KEYS} <= set(problems)


def test_the_scan_of_an_old_settings_file_still_finds_and_empties_them(tmp_path):
    names = [*KEYS, "USER_DB_PASSWORD", "THERAPY_REDIS_PASSWORD"]
    path = tmp_path / "old.env"
    path.write_text("".join(f"{name}=left-over-synthetic-value\n" for name in names), encoding="utf-8")
    assert secret_names_in_env_file(path) == names == blank_secrets(path)
    assert path.read_text(encoding="utf-8") == "".join(f"{name}=\n" for name in names)
