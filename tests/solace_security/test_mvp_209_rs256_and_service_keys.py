"""MVP-209: user tokens RS256-only in strict envs; service tokens signed with per-service keys (kid = service name)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_public_key

from solace_security.auth import (
    AuthSettings,
    InMemoryTokenBlacklist,
    JWTManager,
    TokenType,
    require_strict_token_settings,
)
from solace_security.keys import (
    KeyManager,
    ServiceKeyring,
    ServiceKeySettings,
    TokenKeyConfigError,
    generate_rsa_keypair,
    token_key_config_reason,
)
from solace_security.service_auth import ServiceAuthSettings, ServiceIdentity, ServiceTokenManager

SECRET = "test-secret-key-32-bytes-long!!!"
REPO = Path(__file__).resolve().parents[2]
ORCHESTRATOR, SAFETY = "orchestrator-service", "safety-service"
PRIVATE, PUBLIC = "SERVICE_TOKEN_PRIVATE_KEY_PEM", "SERVICE_TOKEN_PUBLIC_KEYS_JSON"


def _now() -> int:
    return int(time.time())


@pytest.fixture(scope="module")
def keys():
    """(private, public) per name; ``user`` and ``other`` belong to no service."""
    return {name: generate_rsa_keypair(name)[:2] for name in (ORCHESTRATOR, SAFETY, "user", "other")}


@pytest.fixture(autouse=True)
def no_keys_from_outside(monkeypatch, tmp_path):
    for name in (PRIVATE, PUBLIC, "AUTH_ALGORITHM", "AUTH_ACCEPT_LEGACY_HS256", "AUTH_PUBLIC_KEYS_JSON",
                 "AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # the settings read a .env from the working directory


@pytest.fixture
def act_as(monkeypatch, keys):
    def use(name: str) -> None:
        monkeypatch.setenv(PUBLIC, json.dumps({n: keys[n][1] for n in (ORCHESTRATOR, SAFETY)}))
        monkeypatch.setenv(PRIVATE, keys[name][0])
    return use


def _verifier(settings: AuthSettings | None = None) -> JWTManager:
    return JWTManager(settings or AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())


def _manager(name: str) -> ServiceTokenManager:
    return ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=name))


def _rs256(keys, **changes) -> AuthSettings:
    values = {"secret_key": SECRET, "algorithm": "RS256", "private_key_pem": keys["user"][0], "active_kid": "u1",
              "public_keys_json": json.dumps({"u1": keys["user"][1]})}
    return AuthSettings(**(values | changes))


def _claims(**changes) -> dict:
    return {"sub": f"service:{ORCHESTRATOR}", "type": "service", "jti": "j", "iat": _now(), "exp": _now() + 300,
            "iss": "solace-ai", "aud": "solace-ai-api", "metadata": {"service_name": ORCHESTRATOR}} | changes


# ---- user tokens ----


def test_accept_legacy_hs256_defaults_to_false():
    assert AuthSettings(secret_key=SECRET).accept_legacy_hs256 is False


@pytest.mark.parametrize("env", ["staging", "production"])
def test_strict_environment_refuses_hs256_and_the_legacy_flag(monkeypatch, keys, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    with pytest.raises(ValueError, match="RS256"):
        AuthSettings(secret_key=SECRET, algorithm="HS256")
    with pytest.raises(ValueError, match="AUTH_ACCEPT_LEGACY_HS256"):
        _rs256(keys, accept_legacy_hs256=True)
    with pytest.raises(ValueError, match="AUTH_PUBLIC_KEYS_JSON"):
        _rs256(keys, public_keys_json="\n")
    assert _rs256(keys).algorithm == "RS256"


def test_a_service_that_is_strict_on_its_own_can_check_settings_made_outside_strict(keys):
    with pytest.raises(TokenKeyConfigError, match="AUTH_ALGORITHM"):
        require_strict_token_settings(AuthSettings(secret_key=SECRET))
    require_strict_token_settings(_rs256(keys))


@pytest.mark.parametrize("env", ["staging", "production"])
def test_keyset_is_required_in_staging_not_only_production(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    settings = SimpleNamespace(algorithm="RS256", private_key_pem=None, active_kid=None, public_keys_json=None)
    with pytest.raises(RuntimeError, match="AUTH_PUBLIC_KEYS_JSON"):
        KeyManager.from_settings(settings)


def test_a_settings_error_never_quotes_a_key(monkeypatch, keys):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    monkeypatch.setenv("AUTH_PUBLIC_KEYS_JSON", json.dumps({"u1": keys["user"][1]}))
    monkeypatch.setenv("AUTH_CLOCK_SKEW_SECONDS", "sk-not-a-number")
    with pytest.raises(ValueError) as caught:
        AuthSettings()
    assert "clock_skew_seconds" in str(caught.value) and "sk-not-a-number" not in str(caught.value)
    monkeypatch.setenv("AUTH_CLOCK_SKEW_SECONDS", "30")
    with pytest.raises(ValueError) as caught:
        AuthSettings()
    assert "AUTH_ALGORITHM" in token_key_config_reason(caught.value) and SECRET not in str(caught.value)
    assert token_key_config_reason(ValueError(SECRET)) is None


@pytest.mark.parametrize("keyset", [
    "{not json", "[]", '{"u1": 5}', '{"u1": "gibberish"}', '{"": "gibberish"}',
], ids=["not-json", "a-list", "a-number", "no-pem", "blank-id"])
def test_a_malformed_user_keyset_is_refused_by_name(keys, keyset):
    with pytest.raises(TokenKeyConfigError, match="AUTH_PUBLIC_KEYS_JSON") as caught:
        KeyManager.from_settings(_rs256(keys, public_keys_json=keyset))
    assert "gibberish" not in str(caught.value) and caught.value.__cause__ is None


def test_a_private_key_in_the_user_keyset_is_refused(keys):
    with pytest.raises(TokenKeyConfigError, match="AUTH_PUBLIC_KEYS_JSON"):
        KeyManager.from_settings(_rs256(keys, public_keys_json=json.dumps({"u1": keys["user"][0]})))


def test_a_user_key_id_may_not_be_a_service_name(keys):
    with pytest.raises(TokenKeyConfigError, match="AUTH_PUBLIC_KEYS_JSON"):
        _verifier(_rs256(keys, active_kid=SAFETY, public_keys_json=json.dumps({SAFETY: keys["user"][1]})))


def test_a_user_key_may_not_be_a_service_key_too(act_as, keys):
    act_as(SAFETY)
    with pytest.raises(TokenKeyConfigError, match="AUTH_PUBLIC_KEYS_JSON"):
        _verifier(_rs256(keys, public_keys_json=json.dumps({"u1": keys["user"][1], "u0": keys[SAFETY][1]})))


# ---- service tokens ----


def test_hs256_service_token_rejected_once_service_keys_are_configured(act_as):
    act_as(SAFETY)
    legacy = jwt.encode(_claims(), SECRET, algorithm="HS256")
    assert _verifier().decode_token_sync(legacy, TokenType.SERVICE).success is False


async def test_the_async_path_of_every_request_refuses_it_too(act_as):
    legacy = jwt.encode(_claims(), SECRET, algorithm="HS256")
    assert (await _verifier().decode_token_async(legacy)).success is True
    act_as(SAFETY)
    assert (await _verifier().decode_token_async(legacy)).success is False


@pytest.mark.parametrize("env", ["staging", "production"])
def test_strict_never_makes_or_takes_an_hs256_service_token(monkeypatch, keys, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    manager = _verifier(_rs256(keys))
    with pytest.raises(TokenKeyConfigError, match=PRIVATE):
        manager.create_service_token(SAFETY)
    assert manager.decode_token(jwt.encode(_claims(), SECRET, algorithm="HS256")).success is False


def test_service_tokens_are_rs256_with_kid_equal_to_service_name(act_as):
    act_as(ORCHESTRATOR)
    token = _manager(ORCHESTRATOR).create_service_token(ORCHESTRATOR).token
    header = jwt.get_unverified_header(token)
    assert (header["alg"], header["kid"]) == ("RS256", ORCHESTRATOR)
    assert _verifier().decode_token_sync(token, TokenType.SERVICE).success is True
    act_as(SAFETY)
    checked = _manager(SAFETY).validate_service_token(token)
    assert checked.authenticated and checked.service_name == ORCHESTRATOR


def test_only_a_new_service_key_invalidates_the_tokens_of_a_leaked_one(monkeypatch, act_as, keys):
    """What an operator has to rotate in strict: the key of the service, not the shared AUTH_SECRET_KEY."""
    act_as(ORCHESTRATOR)
    monkeypatch.setenv("ENVIRONMENT", "staging")
    stolen = ServiceTokenManager(_rs256(keys), ServiceAuthSettings(service_name=ORCHESTRATOR)).create_service_token(ORCHESTRATOR).token
    new_secret = _rs256(keys, secret_key="another-test-secret-32-bytes-long")
    assert _verifier(new_secret).decode_token(stolen, TokenType.SERVICE).success is True
    monkeypatch.setenv(PUBLIC, json.dumps({ORCHESTRATOR: keys["other"][1], SAFETY: keys[SAFETY][1]}))
    monkeypatch.setenv(PRIVATE, keys[SAFETY][0])
    assert _verifier(new_secret).decode_token(stolen, TokenType.SERVICE).success is False


def test_the_limitations_say_which_secret_to_rotate_after_a_leak():
    text = (REPO / "docs/KNOWN-LIMITATIONS.md").read_text(encoding="utf-8")
    section = " ".join(re.search(r"^### 3\.4 .*?(?=^### )", text, re.M | re.S).group().split())
    leak, = re.findall(r"After a leak of a service token or key[^.]*\.<service>`[^.]*\.", section)
    assert f"rotate `{PRIVATE}.<service>`" in leak
    assert "A new `AUTH_SECRET_KEY` revokes no token there" in section


def test_an_on_behalf_of_token_is_signed_with_the_service_key(act_as):
    act_as(ORCHESTRATOR)
    user = str(uuid4())
    token = _manager(ORCHESTRATOR).create_service_token(ORCHESTRATOR, on_behalf_of=user).token
    assert jwt.get_unverified_header(token)["kid"] == ORCHESTRATOR
    assert _verifier().decode_token(token).payload.metadata["obo_sub"] == user


def test_a_service_cannot_sign_another_services_identity(act_as):
    act_as(SAFETY)
    manager = _manager(SAFETY)
    with pytest.raises(ValueError, match=SAFETY):
        manager.create_service_token(ORCHESTRATOR)
    with pytest.raises(ValueError, match=SAFETY):
        manager.get_or_create_token(ORCHESTRATOR)
    with pytest.raises(ValueError):  # nor below the manager
        manager._jwt_manager.create_service_token(ORCHESTRATOR)
    assert manager.get_or_create_token(SAFETY).service_name == SAFETY


def test_a_manager_without_a_service_name_verifies_and_signs_nothing(act_as):
    act_as(SAFETY)
    token = _manager(SAFETY).create_service_token(SAFETY).token
    assert _verifier().decode_token(token).success is True
    with pytest.raises(ValueError):
        _verifier().create_service_token(SAFETY)
    with pytest.raises(ValueError):
        ServiceTokenManager(AuthSettings(secret_key=SECRET)).create_service_token(SAFETY)


def test_kid_sub_mismatch_is_rejected(act_as, keys):
    act_as(SAFETY)
    forged = jwt.encode(_claims(), keys[SAFETY][0], algorithm="RS256", headers={"kid": SAFETY})
    assert _verifier().decode_token_sync(forged, TokenType.SERVICE).success is False


@pytest.mark.parametrize("kind", ["access", "refresh", "api_key", None])
def test_a_service_key_signs_no_user_token(act_as, keys, kind):
    act_as(SAFETY)
    verifier = _verifier(_rs256(keys))
    own = {"sub": f"service:{SAFETY}", "metadata": {"service_name": SAFETY}}
    good = jwt.encode(_claims(**own), keys[SAFETY][0], algorithm="RS256", headers={"kid": SAFETY})
    assert verifier.decode_token(good).success is True
    forged = jwt.encode(_claims(**own, type=kind), keys[SAFETY][0], algorithm="RS256", headers={"kid": SAFETY})
    assert verifier.decode_token(forged).success is False


def test_the_user_key_signs_no_service_token(act_as, keys):
    act_as(SAFETY)
    verifier = _verifier(_rs256(keys))
    assert verifier.decode_token(verifier.create_access_token("u1")).success is True
    forged = jwt.encode(_claims(), keys["user"][0], algorithm="RS256", headers={"kid": "u1"})
    assert verifier.decode_token(forged).success is False


def test_the_user_key_signs_no_service_token_without_service_keys_either(keys):
    forged = jwt.encode(_claims(), keys["user"][0], algorithm="RS256", headers={"kid": "u1"})
    assert _verifier(_rs256(keys)).decode_token(forged).success is False


def test_plain_dev_without_keys_stays_hs256(monkeypatch):
    """Plain dev mounts files that hold only a line break: no key."""
    monkeypatch.setenv(PRIVATE, "\n")
    monkeypatch.setenv(PUBLIC, "")
    token = _manager(ORCHESTRATOR).create_service_token(ORCHESTRATOR).token
    assert jwt.get_unverified_header(token)["alg"] == "HS256"
    assert _verifier().decode_token(token, TokenType.SERVICE).success is True
    keyring = ServiceKeyring.from_env(ORCHESTRATOR)
    assert (keyring.can_sign, keyring.public_pem_for(ORCHESTRATOR)) == (False, None)


def test_generated_dev_files_mix_hs256_users_with_rs256_services(act_as):
    act_as(ORCHESTRATOR)
    verifier = _verifier()
    user = verifier.create_access_token("u1")
    service = _manager(ORCHESTRATOR).create_service_token(ORCHESTRATOR).token
    assert [jwt.get_unverified_header(t)["alg"] for t in (user, service)] == ["HS256", "RS256"]
    assert verifier.decode_token(user).success and verifier.decode_token(service).success


# ---- partial or wrong service keys, in every environment ----


def _keyset(keys, **changes) -> str:
    return json.dumps({n: keys[n][1] for n in (ORCHESTRATOR, SAFETY)} | changes)


@pytest.mark.parametrize("private, public, named", [
    (lambda k: k[SAFETY][0], lambda k: "\n", PUBLIC),
    (lambda k: "", _keyset, PRIVATE),
    (lambda k: k[SAFETY][0], lambda k: json.dumps({ORCHESTRATOR: k[ORCHESTRATOR][1]}), PUBLIC),
    (lambda k: k[ORCHESTRATOR][0], _keyset, PRIVATE),
    (lambda k: k["other"][0], _keyset, PRIVATE),
    (lambda k: "gibberish", _keyset, PRIVATE),
    (lambda k: k[SAFETY][1], _keyset, PRIVATE),
    (lambda k: k[SAFETY][0], lambda k: "{not json", PUBLIC),
    (lambda k: k[SAFETY][0], lambda k: "{}", PUBLIC),
    (lambda k: k[SAFETY][0], lambda k: _keyset(k, **{"user-1": k["other"][1]}), PUBLIC),
    (lambda k: k[SAFETY][0], lambda k: _keyset(k, **{ORCHESTRATOR: k[SAFETY][1]}), PUBLIC),
    (lambda k: k[SAFETY][0], lambda k: _keyset(k, **{SAFETY: k[SAFETY][0]}), PUBLIC),
], ids=["private-only", "public-only", "own-key-not-published", "another-services-key", "a-key-of-nobody", "no-pem",
        "a-public-key-as-private", "not-json", "empty-keyset", "an-unknown-service", "one-key-for-two", "a-private-key-published"])
def test_partial_or_wrong_service_keys_are_refused_not_ignored(monkeypatch, keys, private, public, named):
    monkeypatch.setenv(PRIVATE, private(keys))
    monkeypatch.setenv(PUBLIC, public(keys))
    with pytest.raises(TokenKeyConfigError, match=named) as caught:
        _manager(SAFETY)
    assert "BEGIN" not in str(caught.value) and "gibberish" not in str(caught.value) and caught.value.__cause__ is None


def test_a_verifier_without_a_name_refuses_a_key_of_nobody(monkeypatch, keys):
    monkeypatch.setenv(PRIVATE, keys["other"][0])
    monkeypatch.setenv(PUBLIC, _keyset(keys))
    with pytest.raises(TokenKeyConfigError, match=PRIVATE):
        _verifier()


def test_a_short_key_is_refused(monkeypatch, keys):
    private, public, _ = generate_rsa_keypair(SAFETY, key_size=1024)
    monkeypatch.setenv(PRIVATE, private)
    monkeypatch.setenv(PUBLIC, _keyset(keys, **{SAFETY: public}))
    with pytest.raises(TokenKeyConfigError, match=f"{PUBLIC}.*2048"):
        _manager(SAFETY)
    monkeypatch.setenv(PUBLIC, _keyset(keys))
    with pytest.raises(TokenKeyConfigError, match=f"{PRIVATE}.*2048"):
        _manager(SAFETY)


def test_keys_on_one_line_are_read(monkeypatch, keys):
    monkeypatch.setenv(PRIVATE, keys[SAFETY][0].replace("\n", "\\n"))
    monkeypatch.setenv(PUBLIC, json.dumps({SAFETY: keys[SAFETY][1].replace("\n", "\\n")}))
    token = _manager(SAFETY).create_service_token(SAFETY).token
    assert _verifier().decode_token(token).success is True


def test_the_lazy_process_manager_names_the_wrong_variable(monkeypatch, keys):
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    monkeypatch.setenv(PRIVATE, keys[SAFETY][0])
    with pytest.raises(TokenKeyConfigError, match=PUBLIC):
        ServiceTokenManager(None, ServiceAuthSettings(service_name=SAFETY)).create_service_token(SAFETY)


def test_the_keyring_and_its_settings_show_no_key(act_as, keys):
    act_as(SAFETY)
    line = keys[SAFETY][0].splitlines()[1]
    assert line not in repr(ServiceKeySettings()) and line not in repr(vars(ServiceKeyring.from_env(SAFETY)))


# ---- scripts/generate_jwt_keys.py ----


def _generate(out: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(REPO / "scripts" / "generate_jwt_keys.py"), "--out-dir", str(out), *args],
                          capture_output=True, text=True, timeout=180)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("generated") / "keys"
    return out, _generate(out, "--services", "all")


def _read(out: Path, name: str) -> str:
    return (out / name).read_text(encoding="utf-8")


def test_generate_jwt_keys_writes_files_and_prints_no_key_material(generated):
    path, out = generated
    assert out.returncode == 0, out.stderr
    assert "BEGIN" not in out.stdout + out.stderr
    keyset = json.loads(_read(path, PUBLIC))
    assert set(keyset) == {service.value for service in ServiceIdentity}
    assert _read(path, f"{PRIVATE}.{ORCHESTRATOR}").startswith("-----BEGIN PRIVATE KEY-----")
    names = {"AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID", "AUTH_PUBLIC_KEYS_JSON", PUBLIC} | {f"{PRIVATE}.{s}" for s in keyset}
    assert {p.name for p in path.iterdir()} == names and names <= set(out.stdout.split())
    lines = {line for name in names if "PRIVATE" in name for line in _read(path, name).splitlines()}
    assert not lines & set(out.stdout.splitlines())


@pytest.mark.skipif(os.name != "posix", reason="owner-only file modes are a POSIX matter")
def test_generated_files_are_for_their_owner_only(generated, tmp_path):
    path, _ = generated
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert {stat.S_IMODE(p.stat().st_mode) for p in path.iterdir()} == {0o600}
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    refused = _generate(shared)
    assert refused.returncode != 0 and not list(shared.iterdir())


def test_generated_files_work_and_the_user_key_id_is_the_one_of_the_deployment(monkeypatch, generated):
    path, _ = generated
    der = load_pem_public_key(json.loads(_read(path, "AUTH_PUBLIC_KEYS_JSON"))[_read(path, "AUTH_ACTIVE_KID")].encode()) \
        .public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    assert _read(path, "AUTH_ACTIVE_KID") == hashlib.sha256(der).hexdigest()[:16]
    monkeypatch.setenv("ENVIRONMENT", "production")
    for name in ("AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID", "AUTH_PUBLIC_KEYS_JSON", PUBLIC):
        monkeypatch.setenv(name, _read(path, name))
    monkeypatch.setenv(PRIVATE, _read(path, f"{PRIVATE}.{ORCHESTRATOR}"))
    monkeypatch.setenv("AUTH_ALGORITHM", "RS256")
    monkeypatch.setenv("AUTH_SECRET_KEY", SECRET)
    settings = AuthSettings()
    verifier = _verifier(settings)
    assert verifier.decode_token(verifier.create_access_token("u1")).success is True
    manager = ServiceTokenManager(settings, ServiceAuthSettings(service_name=ORCHESTRATOR))
    assert manager.validate_service_token(manager.create_service_token(ORCHESTRATOR).token).authenticated is True


def test_generate_jwt_keys_overwrites_only_with_rotate(tmp_path):
    out = tmp_path / "keys"
    assert _generate(out, "--services", f"{ORCHESTRATOR},{SAFETY}").returncode == 0
    before = {p.name: p.read_text() for p in out.iterdir()}
    refused = _generate(out, "--services", SAFETY)
    assert refused.returncode != 0 and "--rotate" in refused.stderr
    assert {p.name: p.read_text() for p in out.iterdir()} == before
    assert _generate(out, "--services", SAFETY, "--rotate").returncode == 0
    after = {p.name: p.read_text() for p in out.iterdir()}
    changed = {name for name in after if after[name] != before[name]}
    assert changed == {"AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID", "AUTH_PUBLIC_KEYS_JSON", PUBLIC, f"{PRIVATE}.{SAFETY}"}
    old, new = json.loads(before[PUBLIC]), json.loads(after[PUBLIC])
    assert new[ORCHESTRATOR] == old[ORCHESTRATOR] and new[SAFETY] != old[SAFETY]
    # The previous user key still verifies, so nobody is signed out; the one before it goes.
    users = json.loads(after["AUTH_PUBLIC_KEYS_JSON"])
    assert set(users) == {before["AUTH_ACTIVE_KID"], after["AUTH_ACTIVE_KID"]}
    assert _generate(out, "--rotate").returncode == 0
    assert set(json.loads(_read(out, "AUTH_PUBLIC_KEYS_JSON"))) == {after["AUTH_ACTIVE_KID"], _read(out, "AUTH_ACTIVE_KID")}


def test_generate_jwt_keys_refuses_an_unknown_service(tmp_path):
    refused = _generate(tmp_path / "keys", "--services", "safety")
    assert refused.returncode != 0 and "safety-service" in refused.stderr and not (tmp_path / "keys").exists()
