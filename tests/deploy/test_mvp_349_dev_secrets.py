"""MVP-349 (+ MVP-348 exposure): every container receives only its own secrets, as files under /run/secrets, in both
profiles. Dev fills those files from the documented dev-only defaults of docker-compose.yml (controller ruling
2026-12-23: a plain ``docker compose up`` boots) or, with docker-compose.secrets.yml, from values generated per
developer. Strict reads files from SOLACE_SECRETS_DIR only. No tool prints a value."""
import dataclasses
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

from deploy.env.registry import (
    APP_SERVICES,
    DEV_BLANK_SECRETS,
    SERVICE_KEYS,
    USER_KEY,
    RegistryError,
    derive_secrets,
    file_secret_sources,
    file_variable,
    generate_value,
    is_service_source,
    load_registry,
    mount_path,
    secret_values_for_render,
    sources,
)
from scripts.db.images import POSTGRES_IMAGE
from tests.deploy.conftest import REPO, _scrubbed_env
from tests.deploy.test_env_contract import _ComposeLoader

DEV_SECRETS = "docker-compose.secrets.yml"
OBSERVABILITY = "docker-compose.observability.yml"
BACKUP = "docker-compose.backup.yml"
TLS_FILES = {"postgres-ca.crt", "server.crt", "server.key"}
COMMITTED = ["dev-jwt-secret-key-minimum-32-chars", "dev-encryption-key-32-characters",
             "8kTaL3nRf9xQpZmVwYdE7gHjKbNcSuW2A5iO0tP4rXs=", "3mBvN7xRtYfW0pLqKjH8dS5gC2eA9iZuO6wTrXnMaQs=",
             "solace-dev-key-change-in-production", "solace_app_dev_only", "solace_migrator_dev_only",
             "solace_superuser_dev_only", "solace_redis_dev_only", "dev-only-insecure-key-32-bytes!!",
             "dev-only-insecure-search-hash-salt", "dev-only-insecure-audit-chain-hmac-key"]
DERIVED = {"REDIS_URL", "DATABASE_URL", "SAFETY_REPO_POSTGRES_DSN", "AUTH_PUBLIC_KEYS_JSON", "AUTH_ACTIVE_KID",
           "SERVICE_TOKEN_PUBLIC_KEYS_JSON"}
# off unless the operator sets them: a generated value would switch a feature on (a login the dev mail sink
# refuses, a Portkey route with a false key)
OPTIONAL = {"LLM_PORTKEY_API_KEY", "LLM_ANTHROPIC_API_KEY", "SMS_AUTH_TOKEN", "GOOGLE_OAUTH_CLIENT_SECRET",
            "AUTH_RETIRED_PUBLIC_KEYS_JSON", "ALERTMANAGER_SMTP_PASSWORD", "ENCRYPTION_RETIRED_KEYS_JSON",
            "AUDIT_HMAC_RETIRED_KEYS_JSON"}

# (profile, fragments): plain dev, dev on generated files, strict; each with every service it can start
STACKS = {"dev": ("dev", (OBSERVABILITY, BACKUP)), "dev-generated": ("dev", (DEV_SECRETS, OBSERVABILITY, BACKUP)),
          "strict": ("strict", (OBSERVABILITY, BACKUP))}


@pytest.fixture(params=sorted(STACKS))
def stack(request, render):
    profile, fragments = STACKS[request.param]
    needed = {"ALERTMANAGER_EMAIL_TO": "ops@solace.example.invalid", "ALERTMANAGER_SMTP_SMARTHOST": "relay.invalid:587",
              "BACKUP_TARGET_DIR": "/mnt/solace-backup/postgres"}
    if request.param == "dev":   # the backup client's CA is a file in every profile
        needed["SOLACE_SECRETS_DIR"] = "/no/generated/files"
    return profile, render(profile, fragments=fragments, profiles=("*",), overrides=needed)


def _raw(name):
    return yaml.load((REPO / name).read_text(encoding="utf-8"), Loader=_ComposeLoader)  # noqa: S506 (a SafeLoader)


def _secret_rows(registry, profile):
    return [v for v in registry if v.secret and v.source and not v.retired and profile in v.profiles]


# --- compose: strict has no fallback, dev keeps its documented defaults -------------------------------------------


@pytest.mark.parametrize("name", ["docker-compose.prod.yml", DEV_SECRETS, OBSERVABILITY, BACKUP])
def test_only_the_dev_compose_file_holds_a_working_secret(registry, name):
    text = (REPO / name).read_text(encoding="utf-8")
    for source in sources([v for v in registry if v.secret]):
        assert not re.search(rf"\$\{{{source}\b", text), (name, source)   # neither a default nor an env value
    assert [i for i, literal in enumerate(COMMITTED) if literal in text] == [], name


@pytest.mark.parametrize("name,profile,directory", [
    ("docker-compose.prod.yml", "strict", "${SOLACE_SECRETS_DIR:?SOLACE_SECRETS_DIR must be set}"),
    (DEV_SECRETS, "dev", "${SOLACE_SECRETS_DIR:-./.secrets/dev}")])
def test_every_secret_is_one_file_of_the_secrets_directory(registry, name, profile, directory):
    declared = {k: v for k, v in _raw(name)["configs"].items() if not k.startswith("strict-")}
    assert declared == {s: {"file": f"{directory}/{s}"} for s in sources(_secret_rows(registry, profile))}


def test_a_strict_secret_is_never_inline_content(render, registry):
    strict = render("strict", fragments=(OBSERVABILITY, BACKUP), profiles=("*",)).config["configs"]
    names = set(sources(_secret_rows(registry, "strict")))
    assert names <= set(strict)
    assert [n for n in sorted(names) if set(strict[n]) != {"name", "file"}] == []


def test_strict_ignores_a_secret_left_in_the_env_file(render, registry):
    # an operator's old .env.prod still holds values: strict must read the files, not that line
    names = sorted({v.source for v in _secret_rows(registry, "strict") if not is_service_source(v.source)})   # no variable names
    r = render("strict", fragments=(OBSERVABILITY, BACKUP), profiles=("*",), env_only={n: "from-the-env-file" for n in names})
    assert "from-the-env-file" not in str(r.config)


def test_the_dev_defaults_are_the_registry_defaults_and_reach_every_service(render, registry):
    # nothing set at all: the documented dev-only values, so `docker compose up` boots on a fresh checkout
    r = render("dev", environment="development", profiles=("*",))
    wrong = [(s, v.name) for v in _secret_rows(registry, "dev") for s in v.services
             if s in r.services and r.container_env(s).get(v.name) != (v.dev_default or "")]
    assert wrong == []


def test_an_env_value_replaces_a_dev_default(render):
    r = render("dev", environment="development", overrides={"POSTGRES_PASSWORD": "synthetic-app-pw"})
    env = r.container_env("safety-service")
    assert env["POSTGRES_PASSWORD"] == r.container_env("postgres")["SOLACE_APP_PASSWORD"] == "synthetic-app-pw"
    assert env["SAFETY_REPO_POSTGRES_DSN"] == "postgresql+asyncpg://solace_app:synthetic-app-pw@postgres:5432/solace"


def test_strict_refuses_the_dev_defaults_of_the_guarded_names(registry):
    from solace_security.production_guards import ProductionGuards
    refused = {n: {x.lower() for x in values} for n, values in ProductionGuards.FORBIDDEN_VALUES.items()}
    rows = [v for v in registry if v.secret and v.dev_default and v.name in refused]
    assert {v.name for v in rows} == {"AUTH_SECRET_KEY", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT",
                                      "POSTGRES_PASSWORD", "AUDIT_HMAC_KEY"}
    assert [v.name for v in rows if v.dev_default.lower() not in refused[v.name]] == []


# --- compose: files, never environment values; each container only its own ----------------------------------------


def test_no_secret_value_in_any_container_environment(stack, registry):
    profile, r = stack
    values = {r.container_env(s)[v.name] for v in _secret_rows(registry, profile) for s in v.services if s in r.services}
    values = {v for v in values if len(v) >= 8}
    assert len(values) >= 10
    for name, svc in r.services.items():
        shown = str([svc.get(k) for k in ("environment", "command", "entrypoint", "healthcheck", "labels")])
        assert not any(value in shown for value in values), name     # a password inside a URL counts too
        plain = {v.name for v in _secret_rows(registry, profile) if name in v.services}
        assert not plain & set(svc.get("environment") or {}), name   # the entrypoint refuses NAME beside NAME_FILE


def test_each_container_mounts_exactly_its_secrets(stack, registry):
    profile, r = stack
    expected, seen = {}, set()
    for v in _secret_rows(registry, profile):
        for svc in v.services:
            assert svc in r.services, (svc, v.name)
            assert r.services[svc]["environment"][file_variable(v)] == mount_path(v), (svc, v.name)
            expected.setdefault(svc, set()).add(v.source)
            seen.add(svc)
    assert {"postgres", "redis", "grafana", "caddy", "weaviate", "alertmanager", "migrate", "pg-backup", "pg-restore",
            "backup"} <= seen
    for name in r.services:
        mounts = r.secret_mounts(name)
        assert {s for s in mounts if s not in TLS_FILES} == expected.get(name, set()), name
        own = {SERVICE_KEYS[name]: "/run/secrets/SERVICE_TOKEN_PRIVATE_KEY_PEM"} if name in SERVICE_KEYS else {}
        assert all(target == own.get(source, f"/run/secrets/{source}") for source, target in mounts.items()), name


def test_strict_never_mounts_a_dev_only_secret(render):
    r = render("strict", fragments=(OBSERVABILITY, BACKUP), profiles=("*",))
    for name, svc in r.services.items():
        assert not {"LLM_PORTKEY_API_KEY", "LLM_ANTHROPIC_API_KEY"} & set(r.secret_mounts(name)), name
        assert not {"LLM_PORTKEY_API_KEY_FILE", "LLM_ANTHROPIC_API_KEY_FILE"} & set(svc.get("environment") or {}), name


def test_every_secret_reader_is_in_the_secrets_group(stack):
    # a generated file is group-readable (0640) for SOLACE_SECRETS_GID; grafana (472) and alertmanager (65534)
    # are not in that group by themselves
    _, r = stack
    readers = [n for n in r.services if set(r.secret_mounts(n)) - TLS_FILES]
    assert {n: r.services[n].get("group_add") for n in readers} == {n: ["1000"] for n in readers}
    assert [n for n in r.services if n not in readers and r.services[n].get("group_add")] == []


def test_the_secrets_group_follows_its_variable(render):
    r = render("dev", overrides={"SOLACE_SECRETS_GID": "1234"})
    assert r.services["grafana"]["group_add"] == r.services["user-service"]["group_add"] == ["1234"]


def test_the_generated_dev_files_reach_every_reader(render, registry):
    r = render("dev", environment="development", fragments=(DEV_SECRETS,), profiles=("*",))
    wrong = [(s, v.name) for v in _secret_rows(registry, "dev") for s in v.services
             if s in r.services and r.container_env(s)[v.name] != r.secret_files[v.source]]
    assert wrong == []


# --- strict: a required secret that is empty (fix round 1: SPEC-1, CRITICAL-1) ------------------------------------

GATE = "/run/solace/require-secrets"
APP_ENTRYPOINT = "/app/docker/entrypoint.sh"


def _strict_app_sources(registry, service, *, required):
    rows = [v for v in _secret_rows(registry, "strict") if service in v.services]
    needed = {v.source for v in rows if v.required_in_strict}
    return sorted(needed if required else {v.source for v in rows} - needed)


def _dockerfile(service):
    build = _raw("docker-compose.yml")["services"][service]["build"]
    return (REPO / build["dockerfile"]).read_text(encoding="utf-8")


def _start(r, service, directory, change=None):
    """Run the service's own strict gate on the host, in front of ``echo started``, with one file changed."""
    values = r.secret_files | (change or {})
    for source, target in r.secret_mounts(service).items():
        if source not in TLS_FILES:
            (directory / target.rpartition("/")[2]).write_text(values[source], encoding="utf-8")
    here = directory.as_posix()
    script = directory / "gate.sh"
    script.write_text(Path(r.config["configs"]["strict-require-secrets"]["file"]).read_text(encoding="utf-8").replace("/run/secrets", here), encoding="utf-8")
    env = {k: v.replace("/run/secrets", here) for k, v in r.services[service]["environment"].items() if v is not None}
    return subprocess.run(["sh", str(script), "echo", "started"], env=env | {"PATH": os.environ["PATH"]},  # noqa: S603, S607
                          capture_output=True, text=True, timeout=30, check=False)


@pytest.mark.parametrize("service", APP_SERVICES)
def test_strict_puts_the_secret_gate_before_the_images_own_command(render, service):
    # the image's ENTRYPOINT stays (it loads the files); only CMD can carry the gate, so compose repeats the CMD
    svc = render("strict").services[service]
    cmd = json.loads(re.findall(r"^CMD (\[.*\])$", _dockerfile(service), re.M)[-1])
    assert f'ENTRYPOINT ["{APP_ENTRYPOINT}"]' in _dockerfile(service) and not svc.get("entrypoint")
    assert svc["command"] == ["sh", GATE, *cmd]
    assert [c["target"] for c in svc["configs"] if c["source"] == "strict-require-secrets"] == [GATE]
    assert not render("dev").services[service].get("command")   # dev runs without a login or an audit key


@pytest.mark.skipif(os.name == "nt", reason="runs the container's POSIX script on the host")
@pytest.mark.parametrize("service", APP_SERVICES)
def test_strict_refuses_an_empty_file_of_every_required_secret(render, registry, tmp_path, service):
    r = render("strict")
    started = _start(r, service, tmp_path)
    assert (started.returncode, started.stdout) == (0, "started\n"), started.stderr
    required = _strict_app_sources(registry, service, required=True)
    assert {"AUDIT_HMAC_KEY", "AUTH_SECRET_KEY", "POSTGRES_PASSWORD", "REDIS_URL"} <= set(required)
    assert service != "notification-service" or {"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD"} <= set(required)
    for source in required:
        for empty in ("", "\n", " \t\r\n"):
            proc = _start(r, service, tmp_path, {source: empty})
            assert proc.returncode != 0 and "started" not in proc.stdout, (source, empty)
            assert source.partition(".")[0] in proc.stderr, source
            assert not [n for n, v in r.secret_files.items() if len(v) >= 8 and v in proc.stderr], source


@pytest.mark.skipif(os.name == "nt", reason="runs the container's POSIX script on the host")
@pytest.mark.parametrize("service", APP_SERVICES)
def test_strict_starts_with_every_optional_secret_empty(render, registry, tmp_path, service):
    r = render("strict")
    optional = _strict_app_sources(registry, service, required=False)
    assert {"ENCRYPTION_RETIRED_KEYS_JSON", "AUDIT_HMAC_RETIRED_KEYS_JSON"} <= set(optional)
    proc = _start(r, service, tmp_path, {n: "" for n in optional})
    assert (proc.returncode, proc.stdout) == (0, "started\n"), proc.stderr


# --- the registry: derived secrets and the files they need --------------------------------------------------------


def test_the_registry_names_the_files_an_operator_supplies(registry):
    named = file_secret_sources(registry)
    assert len(named) == len(set(named)) and not DERIVED & set(named)
    assert OPTIONAL | {"AUTH_SECRET_KEY", "EMAIL_SMTP_USERNAME", "REDIS_PASSWORD"} <= set(named)
    assert set(named) | DERIVED == set(sources([v for v in registry if v.secret]))
    strict = file_secret_sources(registry, "strict")
    assert set(named) - set(strict) == {"LLM_PORTKEY_API_KEY", "LLM_ANTHROPIC_API_KEY"}


def test_env_example_lists_no_derived_secret_and_says_where_strict_reads(registry):
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    listed = {line.split("=", 1)[0] for line in text.splitlines() if "=" in line and not line.startswith("#")}
    supplied = {s for s in file_secret_sources(registry) if not is_service_source(s)}
    assert not DERIVED & listed and supplied <= listed
    header = " ".join(text.split("\n\n", 1)[0].replace("#", " ").split())
    assert "never reads a secret from an env file: each one is the file of that name in SOLACE_SECRETS_DIR" in header

def test_env_example_never_asks_for_a_strict_secret_as_a_line(registry):
    # fix round 3: "required in strict: no" alone reads as "set the line if you need it", which strict ignores
    lines = (REPO / ".env.example").read_text(encoding="utf-8").splitlines()
    comments = {line.partition("=")[0]: lines[i - 1] for i, line in enumerate(lines) if line and not line.startswith("#")}
    rows = {name: rows for name, rows in sources(registry).items() if name in comments and any(r.secret for r in rows)}
    seen = set()
    for name, group in rows.items():
        strict = any("strict" in r.profiles for r in group)
        expected = "as a file" if any(r.required_in_strict for r in group) else "no, the file may be empty" if strict else "no"
        assert f"| required in strict: {expected} |" in comments[name], name
        seen.add(expected)
    assert seen == {"as a file", "no, the file may be empty", "no"} and "ALERTMANAGER_SMTP_PASSWORD" in rows
    # a login set without its password file keeps Alertmanager in a restart loop
    assert "the file ALERTMANAGER_SMTP_PASSWORD" in comments["ALERTMANAGER_SMTP_USERNAME"]


@pytest.fixture(scope="module")
def signing_keys():
    """One key of each signer; the derived keysets need them all (test_mvp_209_key_provisioning.py checks those)."""
    return {source: generate_value("pem") for source in (USER_KEY, *SERVICE_KEYS.values())}


def test_derived_secrets_carry_their_password(registry, signing_keys):
    values = signing_keys | {"REDIS_PASSWORD": "r-pw", "POSTGRES_MIGRATOR_PASSWORD": "m-pw", "POSTGRES_PASSWORD": "a-pw"}
    derived = derive_secrets(registry, values)
    assert set(derived) == DERIVED and {n: v for n, v in derived.items() if n in {"REDIS_URL", "DATABASE_URL", "SAFETY_REPO_POSTGRES_DSN"}} == {
        "REDIS_URL": "redis://:r-pw@redis:6379/0",
        "DATABASE_URL": "postgresql+asyncpg://solace_migrator:m-pw@postgres:5432/solace",
        "SAFETY_REPO_POSTGRES_DSN": "postgresql+asyncpg://solace_app:a-pw@postgres:5432/solace"}


def test_a_derived_secret_without_its_password_is_refused(registry, signing_keys):
    # never a URL with an empty password
    values = signing_keys | {"REDIS_PASSWORD": "", "POSTGRES_MIGRATOR_PASSWORD": "m-pw"}
    with pytest.raises(RegistryError, match="REDIS_URL.*REDIS_PASSWORD") as caught:
        derive_secrets(registry, values)
    assert "m-pw" not in str(caught.value)


@pytest.mark.parametrize("change,message", [
    ({"derive": "redis://:{NOT_A_SOURCE}@redis"}, "NOT_A_SOURCE"),
    ({"derive": "redis://:{ENVIRONMENT}@redis"}, "ENVIRONMENT"),            # not a secret source
    ({"derive": "redis://:{REDIS_URL}@redis"}, "REDIS_URL"),                # derived from itself
    ({"derive": "redis://:fixed@redis"}, "names no source"),
    ({"derive": "redis://:{REDIS_PASSWORD@redis"}, "derive"),
    ({"derive": "redis://:{REDIS_PASSWORD}@redis", "secret": False}, "secret"),
])
def test_a_bad_derive_template_is_refused(tmp_path, change, message):
    data = yaml.safe_load((REPO / "deploy/env/env-contract.yaml").read_text(encoding="utf-8"))
    for row in data["variables"]:
        if row.get("source") == "REDIS_URL":
            row.update(change)
    path = tmp_path / "contract.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(RegistryError, match=re.escape(message)):
        load_registry(path)


def test_file_variable_uses_grafanas_two_underscores(registry):
    names = {v.name: file_variable(v) for v in registry if v.secret}
    assert names["GF_SECURITY_ADMIN_PASSWORD"] == "GF_SECURITY_ADMIN_PASSWORD__FILE"
    assert [n for n, f in names.items() if n != "GF_SECURITY_ADMIN_PASSWORD" and f != f"{n}_FILE"] == []


@pytest.mark.parametrize("profile,blank", [("dev", OPTIONAL | {"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD"}),
                                           ("strict", OPTIONAL - {"LLM_PORTKEY_API_KEY", "LLM_ANTHROPIC_API_KEY"})])
def test_render_values_cover_every_file_and_keep_optional_ones_blank(registry, profile, blank):
    values = secret_values_for_render(registry, profile)
    assert set(values) == set(sources(_secret_rows(registry, profile)))
    assert {n for n, v in values.items() if not v} == blank
    assert values["REDIS_URL"] == f"redis://:{values['REDIS_PASSWORD']}@redis:6379/0"
    assert {"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD"} == set(DEV_BLANK_SECRETS)


def test_render_values_take_the_callers_value_first(registry):
    values = secret_values_for_render(registry, "strict", values={"REDIS_PASSWORD": "given", "SMS_AUTH_TOKEN": "sms"})
    assert (values["REDIS_URL"], values["SMS_AUTH_TOKEN"]) == ("redis://:given@redis:6379/0", "sms")


def test_the_retired_audit_keys_are_an_optional_secret_of_every_app_service(registry):
    # WS-09.11 reads it; without the row the audit key cannot be rotated
    from deploy.env.registry import APP_SERVICES
    row = next(v for v in registry if v.name == "AUDIT_HMAC_RETIRED_KEYS_JSON")
    assert (row.services, row.secret, row.format, row.required_in_strict) == (APP_SERVICES, True, "json", False)


# --- the generator ------------------------------------------------------------------------------------------------


def _generate(out, **kwargs):
    from deploy.env.generate_dev_env import generate
    return generate(out, with_tls=False, **kwargs)


def _read(directory):
    return {p.name: p.read_text(encoding="utf-8") for p in directory.iterdir()}


def test_generator_writes_every_secret_and_two_runs_differ(tmp_path, registry):
    names = _generate(tmp_path / "a")
    first = _read(tmp_path / "a")
    assert set(names) == set(first) == {*sources(_secret_rows(registry, "dev")), "BASIC_AUTH_PASSWORD", "key-ids.json"}
    blank = {n for n, v in first.items() if not v}
    assert blank == OPTIONAL | DEV_BLANK_SECRETS
    _generate(tmp_path / "b")
    second = _read(tmp_path / "b")
    assert [n for n in names if n not in blank and first[n] == second[n]] == []
    assert not [n for n, v in first.items() if any(c in v for c in COMMITTED)]


def test_generated_values_are_usable(tmp_path):
    import bcrypt
    from cryptography.fernet import Fernet
    _generate(tmp_path)
    v = _read(tmp_path)
    assert bcrypt.checkpw(v["BASIC_AUTH_PASSWORD"].encode(), v["BASIC_AUTH_HASH"].encode())
    assert re.fullmatch(r"[0-9a-f]{64}", v["ENCRYPTION_MASTER_KEY"])
    Fernet(v["FERNET_TOKEN_KEY"].encode()), Fernet(v["FERNET_FIELD_KEY"].encode())
    assert re.fullmatch(r"[A-Za-z0-9_-]{24,}", v["REDIS_PASSWORD"])
    assert v["REDIS_URL"] == f"redis://:{v['REDIS_PASSWORD']}@redis:6379/0"
    assert f":{v['POSTGRES_MIGRATOR_PASSWORD']}@" in v["DATABASE_URL"]
    assert f":{v['POSTGRES_PASSWORD']}@" in v["SAFETY_REPO_POSTGRES_DSN"]


def test_generator_refuses_to_overwrite(tmp_path):
    _generate(tmp_path)
    before = _read(tmp_path)
    with pytest.raises(FileExistsError) as caught:
        _generate(tmp_path)
    assert _read(tmp_path) == before and not any(v in str(caught.value) for v in before.values() if v)
    _generate(tmp_path, rotate=True)
    assert _read(tmp_path)["AUTH_SECRET_KEY"] != before["AUTH_SECRET_KEY"]


def test_one_existing_file_stops_the_run_before_anything_is_written(tmp_path):
    (tmp_path / "REDIS_PASSWORD").write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError, match="REDIS_PASSWORD"):
        _generate(tmp_path)
    assert _read(tmp_path) == {"REDIS_PASSWORD": "mine"}


def test_rotation_keeps_the_provider_keys_a_developer_added(tmp_path):
    # the generator writes these blank, so a value in one is the developer's own reissued key
    _generate(tmp_path)
    (tmp_path / "LLM_PORTKEY_API_KEY").write_text("synthetic-developer-key", encoding="utf-8")
    _generate(tmp_path, rotate=True)
    after = _read(tmp_path)
    assert after["LLM_PORTKEY_API_KEY"] == "synthetic-developer-key" and after["SMS_AUTH_TOKEN"] == ""


@pytest.mark.skipif(os.name == "nt", reason="file modes are POSIX; Windows restricts the directory ACL instead")
def test_generated_files_are_readable_by_the_secrets_group_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLACE_SECRETS_GID", "1000" if os.geteuid() == 0 else str(os.getgid()))
    out = tmp_path / "dev"
    _generate(out)
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in out.iterdir()}
    assert modes.pop("BASIC_AUTH_PASSWORD") == 0o600   # mounted nowhere: for the developer only
    assert set(modes.values()) == {0o640}
    assert {p.stat().st_gid for p in out.iterdir() if p.name in modes} == {int(os.environ["SOLACE_SECRETS_GID"])}
    _generate(tmp_path / "wide", mode=0o644)
    assert stat.S_IMODE((tmp_path / "wide" / "REDIS_URL").stat().st_mode) == 0o644


def test_generator_adds_the_postgres_tls_files(tmp_path):
    from deploy.env.generate_dev_env import generate
    names = generate(tmp_path)
    assert TLS_FILES <= set(names) and all((tmp_path / n).read_bytes() for n in TLS_FILES)
    before = (tmp_path / "server.crt").read_bytes()
    generate(tmp_path, rotate=True)
    assert (tmp_path / "server.crt").read_bytes() != before


def test_cli_prints_names_only(tmp_path, capsys):
    from deploy.env.generate_dev_env import main
    out_dir = tmp_path / "dev"
    assert main(["--out", str(out_dir), "--no-tls"]) == 0
    first = _read(out_dir)
    assert main(["--out", str(out_dir), "--no-tls"]) == 1
    assert _read(out_dir) == first
    assert main(["--out", str(out_dir), "--no-tls", "--rotate", "--mode", "0644"]) == 0
    printed = "".join(capsys.readouterr())
    assert "AUTH_SECRET_KEY" in printed and "docker compose down -v" in printed   # the roles keep the old passwords
    for values in (first, _read(out_dir)):
        assert [n for n, v in values.items() if v and v in printed] == []


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "geteuid"), reason="POSIX groups")
def test_cli_names_the_group_to_set_when_it_cannot_give_the_files_away(tmp_path, capsys, monkeypatch):
    from deploy.env import generate_dev_env
    monkeypatch.setattr(generate_dev_env, "_give_to_group", lambda path, gid: False)
    assert generate_dev_env.main(["--out", str(tmp_path / "dev"), "--no-tls"]) == 0
    assert f"SOLACE_SECRETS_GID={os.getgid()}" in "".join(capsys.readouterr())


# --- the env-file scanner -----------------------------------------------------------------------------------------


def test_env_file_scan_lists_names_only_and_blanks_in_place(tmp_path, capsys):
    from deploy.env.scan_env_file import main as scan
    from deploy.env.scan_env_file import secret_names_in_env_file
    env = tmp_path / ".env"
    env.write_text("PORT=8000\nOPENAI_API_KEY=synthetic-111\nSECRET_KEY=synthetic-222\nEMPTY_TOKEN=\n", encoding="utf-8")
    assert secret_names_in_env_file(env) == ["OPENAI_API_KEY", "SECRET_KEY"]
    assert scan([str(env)]) == 1
    out = "".join(capsys.readouterr())
    assert "OPENAI_API_KEY" in out and "synthetic-111" not in out and "synthetic-222" not in out
    assert scan([str(env), "--blank"]) == 0
    assert env.read_text(encoding="utf-8") == "PORT=8000\nOPENAI_API_KEY=\nSECRET_KEY=\nEMPTY_TOKEN=\n"
    assert scan([str(env)]) == 0
    assert "synthetic" not in "".join(capsys.readouterr())


SCAN_TEXT = ("\ufeffAUTH_SECRET_KEY=synthetic-1\r\n"                        # a BOM and CRLF, as Windows editors write
             "# DB_PASSWORD=synthetic-in-a-comment\r\n"                       # a key somebody switched off is still a key
             "export db_password = 'synthetic-2' # note\r\n"
             "DATABASE_URL=postgresql://u:synthetic-3@h/db\r\n"               # a registry secret without a known suffix
             "AWS_SECRET_ACCESS_KEY: synthetic-4\r\n"                         # compose's other separator
             'AUTH_PRIVATE_KEY_PEM="line one\r\nSECOND_API_KEY=inside\r\nend"\r\n'
             "BLANK_API_KEY=''\r\nHASH_TOKEN= #synthetic-6\r\n"                 # compose reads the # as the value
             "AUTH_ALGORITHM=HS256\r\nREDIS_PASSWORD_FILE=/run/secrets/REDIS_PASSWORD\r\nJWT_SECRET_KEY=synthetic-5")


def test_env_file_scan_reads_every_form_compose_reads(tmp_path):
    from deploy.env.scan_env_file import main as scan
    from deploy.env.scan_env_file import secret_names_in_env_file
    env = tmp_path / "settings.env"
    env.write_bytes(SCAN_TEXT.encode("utf-8"))
    os.chmod(env, 0o600)
    assert secret_names_in_env_file(env) == ["AUTH_SECRET_KEY", "DB_PASSWORD", "db_password", "DATABASE_URL",
                                             "AWS_SECRET_ACCESS_KEY", "AUTH_PRIVATE_KEY_PEM", "HASH_TOKEN", "JWT_SECRET_KEY"]
    assert scan([str(env), "--blank"]) == 0
    text = env.read_bytes().decode("utf-8")
    assert secret_names_in_env_file(env) == []
    left = ("synthetic-1", "synthetic-2", "synthetic-3", "synthetic-4", "synthetic-5", "synthetic-6", "in-a-comment", "line one", "inside",
            "end\"")
    assert [part for part in left if part in text] == []
    for kept in ("AUTH_ALGORITHM=HS256\r\n", "REDIS_PASSWORD_FILE=/run/secrets/REDIS_PASSWORD\r\n", "DATABASE_URL=\r\n",
                 "# DB_PASSWORD=\r\n", "BLANK_API_KEY=''\r\n"):
        assert kept in text
    assert stat.S_IMODE(env.stat().st_mode) == 0o600 or os.name == "nt"
    assert [p.name for p in tmp_path.iterdir()] == ["settings.env"]


# Fix round 1 (SPEC-3, CRITICAL-3): "no secret holds a value" is the proof that a rotation is complete, so the scan may
# never say it while key material that it cannot attribute is left.


def _scan(tmp_path, capsys, text):
    from deploy.env.scan_env_file import main as scan
    env = tmp_path / "x.env"
    env.write_bytes(text.encode("utf-8"))
    first = scan([str(env)])
    listed = "".join(capsys.readouterr())
    blanked = scan([str(env), "--blank"])
    after = "".join(capsys.readouterr())
    again = scan([str(env)])
    printed = listed + after + "".join(capsys.readouterr())
    assert "synthetic" not in printed and "MII" not in printed
    return first, listed, blanked, again, env.read_text(encoding="utf-8")


PEM = "-----BEGIN PRIVATE KEY-----{0}MIIsynthetic+/a{0}MIIsyntheticb=={0}-----END PRIVATE KEY-----"
CUT_PEM = "# K_PEM=-----BEGIN PRIVATE KEY-----..."   # a shortened example: no END line of its own


@pytest.mark.parametrize("text,name,left", [
    ("API_TOKEN=#synthetic\n", "API_TOKEN", "API_TOKEN=\n"),
    ("API_TOKEN= # synthetic\n", "API_TOKEN", "API_TOKEN=\n"),
    ("API_TOKEN=\"\" # synthetic\n", "API_TOKEN", "API_TOKEN=\n"),                          # the old value, kept as a note
    ("# OPENAI_API_KEY=synthetic\nA=1\n", "OPENAI_API_KEY", "# OPENAI_API_KEY=\nA=1\n"),
    ("  ## export OPENAI_API_KEY = 'synthetic'\n", "OPENAI_API_KEY", "  ## export OPENAI_API_KEY =\n"),
    ("#AWS_SECRET_ACCESS_KEY: synthetic\n", "AWS_SECRET_ACCESS_KEY", "#AWS_SECRET_ACCESS_KEY:\n"),
    ("# before December: OPENAI_API_KEY=synthetic\n", "OPENAI_API_KEY", "# before December: OPENAI_API_KEY=\n"),
    ("PORT=1 # OPENAI_API_KEY=synthetic\n", "OPENAI_API_KEY", "PORT=1 # OPENAI_API_KEY=\n"),
    ("NOTE='a # b' # OPENAI_API_KEY=synthetic\n", "OPENAI_API_KEY", "NOTE='a # b' # OPENAI_API_KEY=\n"),
    ("AUTH_PRIVATE_KEY_PEM=" + PEM.format("\n") + "\nA=1\n", "AUTH_PRIVATE_KEY_PEM", "AUTH_PRIVATE_KEY_PEM=\nA=1\n"),
    ("# AUTH_PRIVATE_KEY_PEM=\"" + PEM.format("\n# ") + "\"\nA=1\n", "AUTH_PRIVATE_KEY_PEM", "# AUTH_PRIVATE_KEY_PEM=\nA=1\n"),
    ("SIGNING=" + PEM.format("\\n") + "\nA=1\n", "SIGNING", "SIGNING=\nA=1\n"),             # a key under any name
    ("SIGNING=" + PEM.replace("{0}", "\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-256-CBC,0A\n\n", 1).format("\n") + "\nA=1\n",
     "SIGNING", "SIGNING=\nA=1\n"),                                                            # the headers of an encrypted key
    ("# SIGNING=-----BEGIN PRIVATE KEY-----\n# ...\n# -----END PRIVATE KEY-----\nA=1\n", "SIGNING", "# SIGNING=\nA=1\n"),
    ("SIGNING=" + PEM.format("\r\n  ") + "\r\nA=1\r\n", "SIGNING", "SIGNING=\nA=1\n"),                  # indented, CRLF (the text is read with \n)
], ids=lambda v: None if "\n" in v else v)
def test_env_file_scan_finds_and_blanks_what_a_rotation_must_not_miss(tmp_path, capsys, text, name, left):
    first, listed, blanked, again, rest = _scan(tmp_path, capsys, text)
    assert (first, blanked, again) == (1, 0, 0) and f"{name}: " in listed
    assert rest == left


@pytest.mark.parametrize("text,line,left", [
    ('A=1\nX_API_KEY="synthetic\nB=2\n', 2, 'A=1\nX_API_KEY="synthetic\nB=2\n'),                 # the quote never closes
    ("# X_API_KEY='synthetic\nB=2\n", 1, "# X_API_KEY='synthetic\nB=2\n"),
    ("# X_API_KEY='synthetic\nB=2 # the last one'\n", 1, "# X_API_KEY='synthetic\nB=2 # the last one'\n"),   # nor is the comment's
    ('X_API_KEY="synthetic\nB=2\nY_API_KEY="synthetic"\n', 1, None),                            # closed by another line's quote
    ("X_API_KEY=synthetic\nsynthetic-rest\nB=2\n", 2, "X_API_KEY=\nsynthetic-rest\nB=2\n"),
    ("AUTH_PRIVATE_KEY_PEM=-----BEGIN PRIVATE KEY-----\nMIIsynthetic\n", 1, None),                # no END line
    ("A=1\nMIIsyntheticb==\n", 2, None),                                                            # what a hand clean-up left
    ("# -----BEGIN RSA PRIVATE KEY-----\n# MIIsynthetic\n", 1, None),
    # fix round 2 (CRITICAL-1): a value without its own end must not run to the end of a later one
    (f'{CUT_PEM}\nB=2\nLOG_LEVEL=INFO\nK_PEM="{PEM}"\nA=1\n'.replace("{0}", "\n"), 1, f"{CUT_PEM}\nB=2\nLOG_LEVEL=INFO\nK_PEM=\nA=1\n"),
    (f"{CUT_PEM}\nB=2\n# K_PEM={PEM}\nA=1\n".replace("{0}", "\n# "), 1, f"{CUT_PEM}\nB=2\n# K_PEM=\nA=1\n"),
    (f"{CUT_PEM[2:]}\nK_PEM={PEM}\nB=2\n".replace("{0}", "\n"), 1, f"{CUT_PEM[2:]}\nK_PEM=\nB=2\n"),
    *((f"{CUT_PEM[2:]}\n{kept}\nMIIsynthetic\n-----END PRIVATE KEY-----\n", 1, None)
      for kept in ("B=2", "export B=2", "B: 2", "DOMAIN=", "LOG_LEVEL=", "# the mail relay")),
    ('X_API_KEY="synthetic\nB=2\nCOLOR="#fff"\n', 1, 'X_API_KEY="synthetic\nB=2\nCOLOR="#fff"\n'),
    ("X_API_KEY='synthetic\nB=2\n# for the users'\n", 1, "X_API_KEY='synthetic\nB=2\n# for the users'\n"),
])
def test_env_file_scan_never_calls_a_file_clean_that_it_cannot_read(tmp_path, capsys, text, line, left):
    first, listed, blanked, again, rest = _scan(tmp_path, capsys, text)
    assert (first, blanked, again) == (1, 1, 1)
    assert f"line {line}: " in listed and "no secret holds a value" not in listed
    # a setting is never lost to a value that does not end
    assert [s for s in ("B=2", "B: 2", "DOMAIN=", "LOG_LEVEL=", "# the mail relay") if s in text and s not in rest] == []
    assert left is None or rest == left


def test_env_file_scan_ignores_prose_and_blank_comments(tmp_path, capsys):
    text = ("# AUTH_SECRET_KEY: the signing key of every service\n# OPENAI_API_KEY=\n# X_TOKEN=''\n# it's the token, see REDIS_URL\n\n"
            "#\nREDIS_PASSWORD=   \nX_TOKEN='  '\nPORT=1 # a note\n")
    assert _scan(tmp_path, capsys, text)[:4] == (0, "no secret holds a value\n", 0, 0)


def test_env_file_scan_covers_every_registry_secret(tmp_path, registry):
    from deploy.env.scan_env_file import secret_names_in_env_file
    names = sorted({n for v in registry if v.secret for n in (v.name, v.source) if n})
    env = tmp_path / "e"
    env.write_text("".join(f"{n}=synthetic\n" for n in names), encoding="utf-8")
    assert secret_names_in_env_file(env) == names


def test_env_file_scan_leaves_the_rendered_example_alone(tmp_path):
    from deploy.env.scan_env_file import secret_names_in_env_file
    assert secret_names_in_env_file(REPO / ".env.example") == []


def test_env_file_scan_of_a_missing_file_is_an_error(tmp_path, capsys):
    from deploy.env.scan_env_file import main as scan
    assert scan([str(tmp_path / "absent")]) == 2   # neither "none found" nor "secrets found"
    assert "absent" in capsys.readouterr().err


# --- the documented commands (fix round 1: SPEC-2, COMPOSE-1, COMPOSE-2) ------------------------------------------

RECREATE = "up -d --force-recreate"


@pytest.mark.parametrize("name", ["docs/runbooks/secrets.md", "docker-compose.yml", "docker-compose.prod.yml", ".env.example"])
def test_every_place_that_sets_a_secret_says_how_a_change_arrives(name):
    # compose does not compare the content of a config: after a change `up -d` says Running and keeps the old value
    assert RECREATE in (REPO / name).read_text(encoding="utf-8")


def _compose_file_line(name):
    found = set(re.findall(r"COMPOSE_FILE=[^\s'\"`]+", (REPO / name).read_text(encoding="utf-8")))
    return {line for line in found if ";" not in line}   # Windows separates with ;


@pytest.mark.skipif(os.name == "nt", reason="the documented line for Windows uses ;")
def test_the_documented_overlay_setting_holds_for_a_plain_compose_command(tmp_path):
    # one line in .env, so that no later command can fall back to the public defaults or break the containers
    lines = [_compose_file_line(n) for n in ("README.md", "docs/runbooks/secrets.md", DEV_SECRETS)]
    assert lines == [{f"COMPOSE_FILE=docker-compose.yml:{DEV_SECRETS}"}] * 3
    for name in ("docker-compose.yml", DEV_SECRETS):
        shutil.copy(REPO / name, tmp_path / name)
    (tmp_path / ".env").write_text((REPO / ".env.example").read_text(encoding="utf-8") + lines[0].pop() + "\n", encoding="utf-8")
    proc = subprocess.run(["docker", "compose", "config", "--format", "json"], cwd=tmp_path, env=_scrubbed_env(),  # noqa: S603, S607
                          capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr[-1000:]
    configs = json.loads(proc.stdout)["configs"]
    assert configs["AUTH_SECRET_KEY"]["file"] == str(tmp_path / ".secrets/dev/AUTH_SECRET_KEY")


@pytest.mark.parametrize("name", ["README.md", "docs/runbooks/secrets.md", DEV_SECRETS, "deploy/env/generate_dev_env.py"])
def test_no_documented_step_writes_env_through_a_shell(name):
    # fix round 2 (COMPOSE-1): Windows PowerShell 5.1 appends UTF-16 and cmd.exe keeps the single quotes; compose then
    # cannot read .env at all. An editor writes the same line on every system.
    text = (REPO / name).read_text(encoding="utf-8")
    assert re.findall(r"(?:>|\btee\b|Add-Content|Out-File|Set-Content)[^\n]*\.env\b", text) == []
    assert re.search(r"COMPOSE_FILE=\S+", text) and "editor" in text and "Windows" in text


# --- real containers ----------------------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.e2e
@pytest.mark.parametrize("project", ["compose_project", "generated_project"])
def test_dev_stack_boots_with_no_secret_in_docker_inspect(request, project):
    project = request.getfixturevalue(project)
    project.up(["postgres", "redis"])
    values = project.secret_values()
    assert len(values) >= 8
    for svc in ("postgres", "redis"):
        shown = project.inspect_env(svc)
        assert "_FILE=/run/secrets/" in shown and not any(value in shown for value in values), svc
    # every role has the password of its own file; loopback is trusted, so ask through the container's address
    login = ('PGPASSWORD="$(cat /run/secrets/{})" psql -X -h "$(hostname -i)" -U {} -d solace -tAc "select current_user"')
    for user, source in (("solace_app", "POSTGRES_PASSWORD"), ("solace_migrator", "POSTGRES_MIGRATOR_PASSWORD"),
                         ("postgres", "POSTGRES_SUPERUSER_PASSWORD")):
        assert project.exec("postgres", "sh", "-c", login.format(source, user)).strip() == user
    wrong = project.exec("postgres", "sh", "-c", login.format("REDIS_PASSWORD", "solace_app"))
    assert "authentication failed" in wrong or "no password supplied" in wrong


@pytest.mark.integration
@pytest.mark.e2e
def test_every_third_party_container_reads_its_generated_file(generated_project):
    # grafana runs as uid 472 and must read a 0640 file through SOLACE_SECRETS_GID; caddy and weaviate load
    # their one secret through docker/entrypoint.sh
    generated_project.up(["grafana", "weaviate"], profiles=("vector",), wait=False)
    password, key = (generated_project.secret(n) for n in ("GRAFANA_ADMIN_PASSWORD", "WEAVIATE_API_KEY"))
    login = "wget -q -O /dev/null http://admin:{}@127.0.0.1:3000/api/user"
    assert generated_project.poll("grafana", login.format(password))
    assert not generated_project.poll("grafana", login.format("admin"), timeout=2)
    schema = "wget -q -O /dev/null --header 'Authorization: Bearer {}' http://127.0.0.1:8080/v1/schema"
    assert generated_project.poll("weaviate", schema.format(key))
    assert not generated_project.poll("weaviate", schema.format("wrong"), timeout=2)
    for svc, value in (("grafana", password), ("weaviate", key)):
        assert value not in generated_project.inspect_env(svc), svc


@pytest.mark.integration
@pytest.mark.e2e
@pytest.mark.parametrize("service,source", [("redis", "REDIS_PASSWORD"), ("weaviate", "WEAVIATE_API_KEY"),
                                            ("postgres", "POSTGRES_PASSWORD"), ("postgres", "POSTGRES_SUPERUSER_PASSWORD")])
def test_an_empty_secret_file_stops_the_container(generated_project, service, source):
    # a strict render can no longer see an empty value, so the container that needs it must refuse it
    generated_project._profiles.add("vector")   # so that down() also removes weaviate's volume
    (generated_project.secrets_dir / source).write_text("", encoding="utf-8")
    assert generated_project.run(service, check=False, timeout=90).returncode != 0


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("name", ["POSTGRES_PASSWORD", "SOLACE_APP_PASSWORD", "SOLACE_MIGRATOR_PASSWORD"])
@pytest.mark.parametrize("case,message", [("both", "are both set"), ("absent", "does not name a readable file"),
                                          ("empty", "names an empty file")])
def test_the_postgres_wrapper_refuses_a_password_file_it_cannot_use(tmp_path, name, case, message):
    (tmp_path / "pw").write_text("" if case == "empty" else "synthetic-pw\n", encoding="utf-8")
    env = {"POSTGRES_PASSWORD": "synthetic-other", f"{name}_FILE": "/absent" if case == "absent" else "/pw"}
    if case == "both":
        env[name] = "synthetic-other"
    elif name == "POSTGRES_PASSWORD":
        del env[name]
    cmd = ["docker", "run", "--rm", "--network", "none", "--entrypoint", "sh", "-v", f"{tmp_path / 'pw'}:/pw:ro",
           "-v", f"{REPO / 'scripts/db/pg_tls_entrypoint.sh'}:/wrapper.sh:ro", "--tmpfs", "/var/lib/postgresql/data",
           *(a for k, v in env.items() for a in ("-e", f"{k}={v}")), POSTGRES_IMAGE, "/wrapper.sh", "postgres"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)  # noqa: S603
    assert proc.returncode == 1 and f"{name}_FILE {message}" in proc.stderr, proc.stderr[-500:]
    assert "synthetic" not in proc.stdout + proc.stderr


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("content,starts", [("$2a$10$" + "a" * 53, True), ("", False)])
def test_caddy_loads_its_hash_from_the_file_and_refuses_an_empty_one(render, tmp_path, content, starts):
    caddy = render("dev").services["caddy"]
    (tmp_path / "hash").write_text(content + "\n", encoding="utf-8")
    env = {**caddy["environment"], "BASIC_AUTH_HASH_FILE": "/run/secrets/BASIC_AUTH_HASH"}
    adapt = [caddy["command"][0], "validate", *caddy["command"][2:]]   # as `caddy run`, without serving
    cmd = ["docker", "run", "--rm", "--network", "none", "--entrypoint", caddy["entrypoint"][0],
           "-v", f"{tmp_path / 'hash'}:/run/secrets/BASIC_AUTH_HASH:ro",
           "-v", f"{REPO / 'docker/entrypoint.sh'}:{caddy['entrypoint'][1]}:ro",
           "-v", f"{REPO / 'Caddyfile'}:/etc/caddy/Caddyfile:ro",
           *(a for k, v in env.items() for a in ("-e", f"{k}={v}")), caddy["image"], caddy["entrypoint"][1], *adapt]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)  # noqa: S603
    assert (proc.returncode == 0) is starts, proc.stderr[-1500:]


@pytest.mark.integration
@pytest.mark.e2e
def test_a_changed_secret_arrives_with_the_documented_command(compose_project):
    # the server's password and, through the healthcheck, the client's: both come from the one changed line
    compose_project.up(["redis"])
    with compose_project.env_file.open("a", encoding="utf-8") as handle:
        handle.write("REDIS_PASSWORD=synthetic-rotated\n")
    proc = compose_project._call([*RECREATE.split(), "--wait", "redis"])
    assert proc.returncode == 0, proc.stderr[-1000:]
    ask = "REDISCLI_AUTH={} redis-cli ping"
    assert "PONG" in compose_project.exec("redis", "sh", "-c", ask.format("synthetic-rotated"))
    assert "PONG" not in compose_project.exec("redis", "sh", "-c", ask.format(compose_project.secret("REDIS_PASSWORD")))


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("empty", [None, "EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD", "AUDIT_HMAC_KEY"])
def test_the_strict_gate_runs_behind_the_images_entrypoint(render, tmp_path, empty):
    # the app images' base and entry script with notification-service's strict files; its server is replaced by a probe
    r = render("strict")
    svc = r.services["notification-service"]
    (tmp_path / "secrets").mkdir()
    for source, target in r.secret_mounts("notification-service").items():
        if source not in TLS_FILES:
            (tmp_path / target.lstrip("/").removeprefix("run/")).write_text("" if source == empty else r.secret_files[source], encoding="utf-8")
    (tmp_path / "gate").write_text(Path(r.config["configs"]["strict-require-secrets"]["file"]).read_text(encoding="utf-8"), encoding="utf-8")
    image = re.findall(r"^FROM (\S+) AS runtime$", _dockerfile("notification-service"), re.M)[0]
    cmd = ["docker", "run", "--rm", "--network", "none", "--user", "1000", "--entrypoint", "sh",   # no mode bit: the build sets it
           "-v", f"{REPO / 'docker/entrypoint.sh'}:{APP_ENTRYPOINT}:ro", "-v", f"{tmp_path / 'secrets'}:/run/secrets:ro",
           "-v", f"{tmp_path / 'gate'}:{GATE}:ro",
           *(a for k, v in svc["environment"].items() for a in ("-e", f"{k}={v}")),
           image, APP_ENTRYPOINT, *svc["command"][:2], "sh", "-c", 'echo "started as $$, login ${#EMAIL_SMTP_PASSWORD}"']
    os.chmod(tmp_path / "secrets", 0o755)  # noqa: S103 (synthetic values; the container user must enter it)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)  # noqa: S603
    if empty is None:
        length = len(r.secret_files["EMAIL_SMTP_PASSWORD"])
        assert (proc.returncode, proc.stdout) == (0, f"started as 1, login {length}\n"), proc.stderr[-500:]
    else:
        assert proc.returncode != 0 and "started" not in proc.stdout and empty in proc.stderr, proc.stderr[-500:]


@pytest.mark.integration
@pytest.mark.e2e
def test_a_missing_secret_file_stops_compose(generated_project):
    from tests.deploy.conftest import ComposeProjectError
    (generated_project.secrets_dir / "REDIS_PASSWORD").unlink()
    with pytest.raises(ComposeProjectError, match="REDIS_PASSWORD"):
        generated_project.up(["redis"])


def test_the_contract_row_can_be_replaced(registry):
    # EnvVar stays a frozen dataclass: WS-03.8 builds variants of a row with dataclasses.replace
    row = next(v for v in registry if v.name == "REDIS_URL")
    assert dataclasses.replace(row, services=("grafana",)).derive == row.derive
