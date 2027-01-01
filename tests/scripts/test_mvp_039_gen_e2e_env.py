"""python -m scripts.test.gen_e2e_env: per-run E2E secrets (MVP-039, WS-05.4; extended by WS-05.13)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from deploy.key_ids import fingerprint

REPO = Path(__file__).resolve().parents[2]

REGISTRY = """
- {name: AUTH_SECRET_KEY, services: [user-service], secret: true, required_in_strict: true, dev_default: null, notes: "", retired: false}
- {name: ENCRYPTION_MASTER_KEY, services: [user-service], secret: true, required_in_strict: true, dev_default: null, notes: "", retired: false}
- {name: BACKUP_ENCRYPTION_KEY, services: [user-service], secret: true, required_in_strict: true, dev_default: null, notes: "", retired: false}
- {name: BASIC_AUTH_HASH, services: [caddy], secret: true, required_in_strict: true, dev_default: null, notes: "", retired: false}
- {name: ORCHESTRATOR_TURN_TIMEOUT_SECONDS, services: [orchestrator-service], secret: false, required_in_strict: false, dev_default: "20", notes: "", retired: false}
"""

# A stand-in for scripts.db.gen_certs: writes the three IF-22 file names into --out, no key material.
FAKE_CERTS = """
import pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--out") + 1])
san = args[args.index("--san") + 1]
out.mkdir(parents=True, exist_ok=True)
for name in ("postgres-ca.crt", "server.crt", "server.key"):
    (out / name).write_text(f"fake {name} for {san}\\n", encoding="utf-8")
"""


def _gen(tmp_path, *extra, registry=REGISTRY, profile="dev", environment="development"):
    reg = tmp_path / "registry.yaml"; reg.write_text(registry)
    return subprocess.run([sys.executable, "-m", "scripts.test.gen_e2e_env", "--profile", profile, "--environment", environment,  # noqa: S603
                           "--out", str(tmp_path / "run"), "--registry", str(reg), *extra], capture_output=True, text=True, cwd=REPO)


def _env(tmp_path): return dict(l.split("=", 1) for l in (tmp_path / "run" / "e2e.env").read_text().splitlines() if "=" in l)


def test_mvp_039_generates_every_registry_secret_without_printing_values(tmp_path):
    r = _gen(tmp_path); env = _env(tmp_path)
    assert r.returncode == 0 and {"AUTH_SECRET_KEY", "ENCRYPTION_MASTER_KEY", "BACKUP_ENCRYPTION_KEY", "BASIC_AUTH_HASH"} <= env.keys()
    assert re.fullmatch(r"[0-9a-f]{64}", env["ENCRYPTION_MASTER_KEY"].strip('"'))
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", env["BACKUP_ENCRYPTION_KEY"].strip('"'))
    assert "$$2" in env["BASIC_AUTH_HASH"]                                            # bcrypt '$' escaped for compose
    assert all(v.strip('"') not in r.stdout for k, v in env.items() if k != "ORCHESTRATOR_TURN_TIMEOUT_SECONDS")
    # ...nor in their real form: the file escapes '$' as '$$', so also look for the value compose reads
    assert all(v.strip('"').replace("$$", "$") not in r.stdout + r.stderr
               for k, v in env.items() if k != "ORCHESTRATOR_TURN_TIMEOUT_SECONDS")


def test_mvp_349_a_derived_secret_follows_the_registrys_template(tmp_path):
    # one rule for every consumer: the registry's derive template, never a copy of it in the generator
    registry = REGISTRY + (
        "- {name: REDIS_PASSWORD, source: REDIS_PASSWORD, services: [redis], secret: true}\n"
        "- {name: REDIS_URL, source: REDIS_URL, derive: 'redis://:{REDIS_PASSWORD}@redis:6379/0', services: [x], secret: true}\n"
        "- {name: NEW_DSN, source: NEW_DSN, derive: 'pg://u:{REDIS_PASSWORD}@h/{AUTH_SECRET_KEY}', services: [x], secret: true}\n")
    assert _gen(tmp_path, registry=registry).returncode == 0
    env = {k: v.strip('"') for k, v in _env(tmp_path).items()}
    assert env["REDIS_PASSWORD"] and env["REDIS_URL"] == f"redis://:{env['REDIS_PASSWORD']}@redis:6379/0"
    assert env["NEW_DSN"] == f"pg://u:{env['REDIS_PASSWORD']}@h/{env['AUTH_SECRET_KEY']}"


def test_mvp_349_a_derived_secret_without_its_source_fails_loud(tmp_path):
    registry = REGISTRY + "- {name: REDIS_URL, source: REDIS_URL, derive: 'redis://:{ABSENT}@redis', services: [x], secret: true}\n"
    r = _gen(tmp_path, registry=registry)
    assert r.returncode == 2 and "REDIS_URL" in r.stderr and "ABSENT" in r.stderr
    assert not (tmp_path / "run").exists()


def test_mvp_039_unknown_secret_name_fails_loud(tmp_path):
    r = _gen(tmp_path, registry=REGISTRY + "- {name: NEW_VENDOR_TOKEN, services: [x], secret: true, required_in_strict: true, dev_default: null, notes: '', retired: false}\n")
    assert r.returncode == 2 and "no format rule for NEW_VENDOR_TOKEN" in r.stderr


def test_mvp_039_refuses_to_overwrite_without_rotate(tmp_path):
    assert _gen(tmp_path).returncode == 0
    assert _gen(tmp_path).returncode != 0
    first = _env(tmp_path)["AUTH_SECRET_KEY"]; assert _gen(tmp_path, "--rotate").returncode == 0
    assert _env(tmp_path)["AUTH_SECRET_KEY"] != first


def test_mvp_039_profiles_set_the_smtp_tls_mode(tmp_path):
    # dev -> E2E_SMTP_TLS_MODE=none; strict (gen_certs replaced through --certs-cmd) -> starttls and
    # E2E_SSL_CERT_FILE=/run/secrets/e2e-ca.crt
    fake = tmp_path / "fake_certs.py"
    fake.write_text(FAKE_CERTS, encoding="utf-8")
    certs_cmd = f'"{sys.executable}" "{fake}"'

    dev = tmp_path / "dev"
    dev.mkdir()
    assert _gen(dev, "--certs-cmd", certs_cmd).returncode == 0
    dev_env = _env(dev)
    assert dev_env["E2E_SMTP_TLS_MODE"].strip('"') == "none" and "E2E_SSL_CERT_FILE" not in dev_env
    assert dev_env["ENVIRONMENT"].strip('"') == "development"

    strict = tmp_path / "strict"
    strict.mkdir()
    r = _gen(strict, "--certs-cmd", certs_cmd, profile="strict", environment="production")
    assert r.returncode == 0, r.stderr
    env = _env(strict)
    assert env["E2E_SMTP_TLS_MODE"].strip('"') == "starttls"
    assert env["E2E_SSL_CERT_FILE"].strip('"') == "/run/secrets/e2e-ca.crt"
    assert env["ENVIRONMENT"].strip('"') == "production"
    secrets_dir = strict / "run" / "secrets"
    assert Path(env["SOLACE_SECRETS_DIR"].strip('"')) == secrets_dir
    # the Postgres TLS files (IF-22 names, SAN postgres) and the mailpit CA, certificate and key (SAN mailpit)
    assert {p.name for p in secrets_dir.iterdir()} - {"AUTH_SECRET_KEY", "ENCRYPTION_MASTER_KEY", "BACKUP_ENCRYPTION_KEY",
                                                      "BASIC_AUTH_HASH", "key-ids.json"} == {
        "postgres-ca.crt", "server.crt", "server.key", "e2e-ca.crt", "mailpit.crt", "mailpit.key"}
    assert "for postgres" in (secrets_dir / "server.crt").read_text() and "for mailpit" in (secrets_dir / "mailpit.crt").read_text()
    assert "for mailpit" in (secrets_dir / "e2e-ca.crt").read_text()
    assert (strict / "run" / RUN_MARKER).is_file()          # the marker the harness checks before deleting a run dir

    mismatch = tmp_path / "mismatch"
    mismatch.mkdir()
    assert _gen(mismatch, "--certs-cmd", certs_cmd, profile="strict", environment="development").returncode == 2


RUN_MARKER = ".solace-e2e-run"


def _fake_certs_cmd(tmp_path) -> str:
    fake = tmp_path / "fake_certs.py"
    fake.write_text(FAKE_CERTS, encoding="utf-8")
    return f'"{sys.executable}" "{fake}"'


def test_mvp_039_a_strict_value_without_a_rule_stops_before_anything_is_written(tmp_path):
    # a required non-secret source with neither strict_default nor example: exit 2 and no key material on disk
    registry = REGISTRY + ("- {name: NEW_OPERATOR_SETTING, source: NEW_OPERATOR_SETTING, services: [x], secret: false, "
                           "required_in_strict: true, dev_default: null, notes: '', retired: false}\n")
    r = _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), registry=registry, profile="strict",
             environment="production")
    assert r.returncode == 2 and "no format rule for NEW_OPERATOR_SETTING" in r.stderr
    assert not (tmp_path / "run").exists()


def test_mvp_039_refuses_a_foreign_non_empty_directory(tmp_path):
    # --out must be new, empty, or an earlier run (it carries the run marker); nothing in a foreign directory is
    # touched (no ACL change, no file), with or without --rotate
    run = tmp_path / "run"
    run.mkdir()
    (run / "notes.txt").write_text("operator data", encoding="utf-8")
    for extra in ((), ("--rotate",)):
        r = _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), *extra)
        assert r.returncode == 1 and "not an e2e run dir" in r.stderr, r.stderr
        assert sorted(p.name for p in run.iterdir()) == ["notes.txt"]


class _PosixOs:
    """The generator's view of a POSIX host: os.name 'posix' and recorded chmod calls; the rest is the real os."""

    name = "posix"

    def __init__(self, modes: dict[str, int]) -> None:
        self._modes = modes

    def chmod(self, path, mode) -> None:
        self._modes[Path(path).name] = mode

    def __getattr__(self, attr):
        import os

        return getattr(os, attr)


def test_mvp_039_posix_modes_let_the_containers_read_what_they_mount(tmp_path, monkeypatch):
    # Compose file secrets are bind mounts that keep the host owner and mode. The app services and migrate run as
    # appuser (uid 1000) and read the CAs, so the CA and certificate files are 0644. The keys stay 0600 (owner: the
    # generating user): mailpit (image without USER) and postgres (its TLS wrapper copies the key before stepping
    # down) read them as root. The run dir and secrets/ are 0700; a mounted file is not reached through them.
    from scripts.test import gen_e2e_env

    modes: dict[str, int] = {}
    monkeypatch.setattr(gen_e2e_env, "os", _PosixOs(modes))
    fake = tmp_path / "fake_certs.py"
    fake.write_text(FAKE_CERTS, encoding="utf-8")
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    gen_e2e_env._write_certs([sys.executable, str(fake)], secrets_dir, strict=True)
    assert modes == {"e2e-ca.crt": 0o644, "mailpit.crt": 0o644, "postgres-ca.crt": 0o644, "server.crt": 0o644,
                     "mailpit.key": 0o600, "server.key": 0o600}


def test_mvp_039_posix_run_files_have_the_documented_modes(tmp_path):
    import os
    import stat

    if os.name == "nt":
        import pytest

        pytest.skip("file modes are POSIX; Windows restricts the directory ACL instead")
    assert _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), profile="strict",
                environment="production").returncode == 0
    run = tmp_path / "run"
    mode = {p.relative_to(run).as_posix(): stat.S_IMODE(p.stat().st_mode) for p in run.rglob("*")}
    assert mode["secrets"] == 0o700 and mode["e2e.env"] == 0o600 and stat.S_IMODE(run.stat().st_mode) == 0o700
    assert mode["secrets/e2e-ca.crt"] == mode["secrets/postgres-ca.crt"] == mode["secrets/server.crt"] == 0o644
    assert mode["secrets/mailpit.crt"] == 0o644 and mode["secrets/mailpit.key"] == mode["secrets/server.key"] == 0o600
    # app services (uid 1000), grafana (472) and alertmanager (65534) read their secrets; the 0700 directories above
    # keep every other user of the host away
    assert mode["secrets/AUTH_SECRET_KEY"] == mode["secrets/BASIC_AUTH_HASH"] == 0o644


def test_mvp_039_alert_mail_settings_exist_in_both_profiles(tmp_path):
    # docker-compose.observability.yml stops the render without a recipient and a relay, also in dev
    certs = _fake_certs_cmd(tmp_path)
    registry = REGISTRY + "".join(
        f"- {{name: {name}, source: {name}, services: [alertmanager], secret: false, required_in_strict: true, "
        f"dev_default: '', example: '{example}', notes: '', retired: false}}\n"
        for name, example in (("ALERTMANAGER_EMAIL_TO", "ops@solace.example.invalid"),
                              ("ALERTMANAGER_SMTP_SMARTHOST", "smtp.ops-mail.example.invalid:587")))
    for profile, environment in (("dev", "development"), ("strict", "production")):
        lane = tmp_path / profile
        lane.mkdir()
        assert _gen(lane, "--certs-cmd", certs, registry=registry, profile=profile, environment=environment).returncode == 0
        alert = {k: v.strip('"') for k, v in _env(lane).items() if k.startswith("ALERTMANAGER_")}
        expected = {"ALERTMANAGER_EMAIL_TO": "ops-alerts@test.invalid", "ALERTMANAGER_EMAIL_FROM": "alerts@test.invalid",
                    "ALERTMANAGER_SMTP_SMARTHOST": "mailpit:1025"}
        if profile == "dev":        # strict keeps the deployed default, STARTTLS
            expected["ALERTMANAGER_SMTP_REQUIRE_TLS"] = "false"
        assert alert == expected, profile


def test_d04_no_provider_key_is_generated(tmp_path):
    registry = REGISTRY + "".join(
        f"- {{name: {name}, services: [x], secret: true, dev_default: null, notes: '', retired: false}}\n"
        for name in ("LLM_PORTKEY_API_KEY", "LLM_ANTHROPIC_API_KEY"))
    assert _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), registry=registry).returncode == 0
    assert [name for name in _env(tmp_path) if name.startswith("LLM_")] == []


SECRET_REGISTRY = REGISTRY + (
    "- {name: REDIS_PASSWORD, source: REDIS_PASSWORD, services: [redis], secret: true, required_in_strict: true}\n"
    "- {name: REDIS_URL, source: REDIS_URL, derive: 'redis://:{REDIS_PASSWORD}@redis:6379/0', services: [x], secret: true}\n"
    "- {name: EMAIL_SMTP_USERNAME, source: EMAIL_SMTP_USERNAME, services: [x], secret: true, required_in_strict: true}\n"
    "- {name: ENCRYPTION_RETIRED_KEYS_JSON, source: ENCRYPTION_RETIRED_KEYS_JSON, services: [x], secret: true}\n"
    "- {name: SMS_AUTH_TOKEN, source: SMS_AUTH_TOKEN, services: [x], secret: true}\n"
    "- {name: LLM_PORTKEY_API_KEY, source: LLM_PORTKEY_API_KEY, services: [x], profiles: [dev], secret: true}\n")
STRICT_FILES = {"AUTH_SECRET_KEY", "ENCRYPTION_MASTER_KEY", "BACKUP_ENCRYPTION_KEY", "BASIC_AUTH_HASH", "REDIS_PASSWORD", "REDIS_URL",
                "EMAIL_SMTP_USERNAME", "ENCRYPTION_RETIRED_KEYS_JSON", "SMS_AUTH_TOKEN"}
CERT_FILES = {"postgres-ca.crt", "server.crt", "server.key", "e2e-ca.crt", "mailpit.crt", "mailpit.key"}


def test_mvp_039_strict_writes_secret_files_and_name_file_vars(tmp_path):
    r = _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), registry=SECRET_REGISTRY, profile="strict",
             environment="production")
    assert r.returncode == 0, r.stderr
    env, secrets_dir = {k: v.strip('"') for k, v in _env(tmp_path).items()}, tmp_path / "run" / "secrets"
    files = {p.name: p.read_text(encoding="utf-8") for p in secrets_dir.iterdir() if p.name not in CERT_FILES}
    ids = json.loads(files.pop("key-ids.json"))        # for the backup containers (WS-03.10)
    assert ids["ENCRYPTION_MASTER_KEY"] == fingerprint("ENCRYPTION_MASTER_KEY", files["ENCRYPTION_MASTER_KEY"])
    assert set(ids) == {"ENCRYPTION_MASTER_KEY", "ENCRYPTION_RETIRED_KEYS_JSON", "BACKUP_ENCRYPTION_KEY", "retired"}
    assert set(files) == STRICT_FILES                                        # none for a dev-only secret
    assert not STRICT_FILES & env.keys()
    assert {n: env.get(f"{n}_FILE") for n in STRICT_FILES} == {n: f"/run/secrets/{n}" for n in STRICT_FILES}
    assert {n for n, v in files.items() if not v} == {"SMS_AUTH_TOKEN"}      # optional: empty, so that it can be mounted
    assert files["REDIS_URL"] == f"redis://:{files['REDIS_PASSWORD']}@redis:6379/0"
    assert files["ENCRYPTION_RETIRED_KEYS_JSON"] == "{}"
    # the hash is a plain file: no compose escaping; its password stays in e2e.env for the harness
    import bcrypt
    assert bcrypt.checkpw(env["E2E_BASIC_AUTH_PASSWORD"].encode(), files["BASIC_AUTH_HASH"].encode())
    everything = (tmp_path / "run" / "e2e.env").read_text(encoding="utf-8") + r.stdout + r.stderr
    assert [n for n, v in files.items() if len(v) >= 8 and v in everything] == []


def test_mvp_039_dev_keeps_its_values_in_the_env_file(tmp_path):
    # dev interpolates them into docker-compose.yml's inline files, so it needs no secret file of its own
    assert _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), registry=SECRET_REGISTRY).returncode == 0
    env = _env(tmp_path)
    assert {"AUTH_SECRET_KEY", "REDIS_PASSWORD", "REDIS_URL", "BASIC_AUTH_HASH"} <= env.keys()
    assert not [name for name in env if name.endswith("_FILE") and name != "E2E_SSL_CERT_FILE"]
    assert not {"EMAIL_SMTP_USERNAME", "SMS_AUTH_TOKEN", "LLM_PORTKEY_API_KEY"} & env.keys()
    assert {p.name for p in (tmp_path / "run" / "secrets").iterdir()} == {"e2e-ca.crt", "mailpit.crt", "mailpit.key"}


def test_mvp_039_a_strict_rotation_replaces_the_secret_files(tmp_path):
    certs = _fake_certs_cmd(tmp_path)
    path = tmp_path / "run" / "secrets" / "AUTH_SECRET_KEY"
    strict = {"registry": SECRET_REGISTRY, "profile": "strict", "environment": "production"}
    assert _gen(tmp_path, "--certs-cmd", certs, **strict).returncode == 0
    first = path.read_text(encoding="utf-8")
    assert _gen(tmp_path, "--certs-cmd", certs, "--rotate", **strict).returncode == 0
    assert path.read_text(encoding="utf-8") != first


def test_mvp_037_a_strict_run_has_a_backup_target_of_its_own(tmp_path):
    # never the registry's example, which is a path of a real host; docker-compose.backup.yml mounts only an existing one
    registry = REGISTRY + ("- {name: BACKUP_TARGET_DIR, source: BACKUP_TARGET_DIR, services: [compose], secret: false, required_in_strict: true, "
                           "dev_default: '', example: /mnt/solace-backup/postgres, notes: '', retired: false}\n")
    certs = _fake_certs_cmd(tmp_path)
    strict = {"registry": registry, "profile": "strict", "environment": "production"}
    assert _gen(tmp_path, "--certs-cmd", certs, **strict).returncode == 0
    target = tmp_path / "run" / "backup-target"
    assert Path(_env(tmp_path)["BACKUP_TARGET_DIR"].strip('"')) == target and target.is_dir()
    (target / "wal").mkdir()     # a rotated run has another key and another database: it must not find these
    assert _gen(tmp_path, "--certs-cmd", certs, "--rotate", **strict).returncode == 0
    assert target.is_dir() and not list(target.iterdir())
    (tmp_path / "dev").mkdir()
    assert _gen(tmp_path / "dev", "--certs-cmd", certs, registry=registry).returncode == 0
    assert "BACKUP_TARGET_DIR" not in _env(tmp_path / "dev")     # dev runs without the backup fragment


KEY_REGISTRY = REGISTRY + (
    "- {name: AUTH_PRIVATE_KEY_PEM, source: AUTH_PRIVATE_KEY_PEM, services: [user-service], secret: true, format: pem}\n"
    "- {name: AUTH_RETIRED_PUBLIC_KEYS_JSON, source: AUTH_RETIRED_PUBLIC_KEYS_JSON, services: [user-service], secret: true, format: json}\n"
    "- {name: AUTH_PUBLIC_KEYS_JSON, source: AUTH_PUBLIC_KEYS_JSON, derive: rsa-user-keyset, services: [x], secret: true}\n"
    "- {name: AUTH_ACTIVE_KID, source: AUTH_ACTIVE_KID, derive: rsa-user-kid, services: [x], secret: true}\n"
    "- {name: SERVICE_TOKEN_PUBLIC_KEYS_JSON, source: SERVICE_TOKEN_PUBLIC_KEYS_JSON, derive: rsa-service-keyset, services: [x], secret: true}\n"
    + "".join(f"- {{name: SERVICE_TOKEN_PRIVATE_KEY_PEM, source: SERVICE_TOKEN_PRIVATE_KEY_PEM.{service}, services: [{service}], "
              "secret: true, format: pem}\n" for service in (
                  "orchestrator-service", "user-service", "safety-service", "notification-service", "diagnosis-service",
                  "memory-service", "therapy-service", "personality-service", "analytics-service")))


def test_mvp_209_strict_writes_the_signing_keys_and_their_keysets(tmp_path):
    import json

    from cryptography.hazmat.primitives import serialization

    from solace_security.keys import KeyManager
    r = _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), registry=KEY_REGISTRY, profile="strict", environment="production")
    assert r.returncode == 0, r.stderr
    files = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "run" / "secrets").iterdir()}
    keyset = json.loads(files["SERVICE_TOKEN_PUBLIC_KEYS_JSON"])
    assert len(set(keyset.values())) == 9
    for service, public in keyset.items():
        private = serialization.load_pem_private_key(files[f"SERVICE_TOKEN_PRIVATE_KEY_PEM.{service}"].encode(), password=None)
        assert private.public_key() == serialization.load_pem_public_key(public.encode()), service
    issuer = KeyManager(active_kid=files["AUTH_ACTIVE_KID"], private_pem=files["AUTH_PRIVATE_KEY_PEM"],
                        public_keys=json.loads(files["AUTH_PUBLIC_KEYS_JSON"]))
    assert issuer.kids() == [issuer.active_kid] and issuer.sign({"sub": "synthetic"})
    assert files["AUTH_RETIRED_PUBLIC_KEYS_JSON"] == ""
    env = _env(tmp_path)
    assert env["AUTH_PUBLIC_KEYS_JSON_FILE"].strip('"') == "/run/secrets/AUTH_PUBLIC_KEYS_JSON"
    assert not [name for name in env if "." in name]      # a file name with a dot is no variable
    assert "BEGIN" not in (tmp_path / "run" / "e2e.env").read_text(encoding="utf-8") + r.stdout + r.stderr


def test_mvp_209_dev_gets_no_signing_key(tmp_path):
    # plain dev signs HS256, and its env file can hold neither the names with a dot nor a keyset
    r = _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), registry=KEY_REGISTRY)
    assert r.returncode == 0, r.stderr
    assert not [name for name in _env(tmp_path) if name.startswith(("SERVICE_TOKEN_", "AUTH_P", "AUTH_ACTIVE", "AUTH_RETIRED"))]
    assert {p.name for p in (tmp_path / "run" / "secrets").iterdir()} == {"e2e-ca.crt", "mailpit.crt", "mailpit.key"}


def test_mvp_209_a_keyset_without_all_its_keys_fails_loud(tmp_path):
    registry = "\n".join(line for line in KEY_REGISTRY.splitlines() if "PEM.memory-service" not in line) + "\n"
    r = _gen(tmp_path, "--certs-cmd", _fake_certs_cmd(tmp_path), registry=registry, profile="strict", environment="production")
    assert r.returncode == 2 and "SERVICE_TOKEN_PRIVATE_KEY_PEM.memory-service" in r.stderr
    assert not (tmp_path / "run").exists()
