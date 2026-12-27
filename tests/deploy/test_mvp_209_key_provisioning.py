"""Supports MVP-209 (WS-03.14): each container holds only its own signing key; only user-service holds the user-token
issuer key; strict rejects legacy HS256; the public keysets match the private keys. Every key here is made by the test."""
import hashlib
import json
import re
from types import SimpleNamespace

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from deploy.env import generate_dev_env
from deploy.env.generate_dev_env import generate
from deploy.env.registry import (
    APP_SERVICES,
    RegistryError,
    file_secret_sources,
    generate_value,
    load_registry,
    secret_file_owner,
    secret_values_for_render,
)
from deploy.render_secrets import DictSource, SecretMissingError, SecretRenderError, check_encrypted
from deploy.render_secrets import render as render_files
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenType
from solace_security.keys import KeyManager
from tests.deploy.conftest import REPO

DEV_SECRETS = "docker-compose.secrets.yml"
FRAGMENTS = ("docker-compose.observability.yml", "docker-compose.backup.yml")
USER_KEY = "AUTH_PRIVATE_KEY_PEM"
RETIRED = "AUTH_RETIRED_PUBLIC_KEYS_JSON"
SERVICE_KEY = "SERVICE_TOKEN_PRIVATE_KEY_PEM"
SERVICE_KEYS = {name: f"{SERVICE_KEY}.{name}" for name in APP_SERVICES}
KEYSETS = ("AUTH_PUBLIC_KEYS_JSON", "AUTH_ACTIVE_KID", "SERVICE_TOKEN_PUBLIC_KEYS_JSON")
RUNBOOK = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")


def _public(private_pem):
    key = serialization.load_pem_private_key(private_pem.encode(), password=None).public_key()
    return key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def _kid(public_pem):
    der = serialization.load_pem_public_key(public_pem.encode()).public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(der).hexdigest()[:16]


def _pem(key):
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()


# --- compose ------------------------------------------------------------------------------------------------------


def test_each_service_mounts_only_its_own_signing_key(render):
    r = render("strict", fragments=FRAGMENTS, profiles=("*",))
    for name in r.services:
        mounts = r.secret_mounts(name)
        held = {s: path for s, path in mounts.items() if s.startswith(SERVICE_KEY)}
        assert held == ({SERVICE_KEYS[name]: f"/run/secrets/{SERVICE_KEY}"} if name in APP_SERVICES else {}), name
        assert (USER_KEY in mounts) == (name == "user-service"), name


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_strict_is_rs256_whatever_the_env_file_says(render, environment):
    # an old or a hostile settings file must not switch a validator back to the shared HS256 secret, nor add a key of its own
    weaker = {"AUTH_ALGORITHM": "HS256", "AUTH_ACCEPT_LEGACY_HS256": "true", "AUTH_ACTIVE_KID": "from-the-env-file",
              "AUTH_PUBLIC_KEYS_JSON": "from-the-env-file", "SERVICE_TOKEN_PUBLIC_KEYS_JSON": "from-the-env-file"}
    r = render("strict", environment=environment, env_only=weaker)
    for name in APP_SERVICES:
        env = r.services[name]["environment"]
        assert (env["AUTH_ALGORITHM"], env["AUTH_ACCEPT_LEGACY_HS256"]) == ("RS256", "false"), name
        assert [env[f"{n}_FILE"] for n in KEYSETS] == [f"/run/secrets/{n}" for n in KEYSETS], name
    assert "from-the-env-file" not in str(r.config)


def _auth(env):
    """The settings a container builds from its environment."""
    def value(name):
        return env.get(f"AUTH_{name}") or None
    return AuthSettings(secret_key=env["AUTH_SECRET_KEY"], algorithm=env["AUTH_ALGORITHM"], private_key_pem=value("PRIVATE_KEY_PEM"),
                        active_kid=value("ACTIVE_KID"), public_keys_json=value("PUBLIC_KEYS_JSON"),
                        accept_legacy_hs256=env["AUTH_ACCEPT_LEGACY_HS256"] == "true")


def test_every_strict_service_accepts_the_issuers_tokens_and_no_forged_one(render):
    r = render("strict")
    issuer = JWTManager(_auth(r.container_env("user-service")), token_blacklist=InMemoryTokenBlacklist())
    token = issuer.create_access_token("synthetic-user")
    assert jwt.get_unverified_header(token)["alg"] == "RS256"
    shared = r.container_env("safety-service")["AUTH_SECRET_KEY"]
    forged = jwt.encode(jwt.decode(token, options={"verify_signature": False}), shared, algorithm="HS256")
    for name in APP_SERVICES:
        manager = JWTManager(_auth(r.container_env(name)), token_blacklist=InMemoryTokenBlacklist())
        assert manager.decode_token(token, TokenType.ACCESS).success, name
        assert not manager.decode_token(forged, TokenType.ACCESS).success, name
        # service tokens must work between any two services
        assert manager.decode_token(issuer.create_service_token("safety-service", []), TokenType.SERVICE).success, name
        if name != "user-service":
            with pytest.raises(RuntimeError):
                manager.create_access_token("synthetic-user")


def test_every_strict_service_can_prove_who_it_is(render):
    r = render("strict")
    for name in APP_SERVICES:
        env = r.container_env(name)
        keyset = json.loads(env["SERVICE_TOKEN_PUBLIC_KEYS_JSON"])
        assert set(keyset) == set(APP_SERVICES) and len(set(keyset.values())) == len(APP_SERVICES), name
        assert keyset[name] == _public(env[SERVICE_KEY]), name


def test_plain_dev_has_no_keys_and_signs_hs256(render):
    r = render("dev", environment="development")
    for name in APP_SERVICES:
        env = r.container_env(name)
        assert (env["AUTH_ALGORITHM"], env["AUTH_ACCEPT_LEGACY_HS256"]) == ("HS256", "true"), name
        assert {n: env[n] for n in (*KEYSETS, SERVICE_KEY)} == dict.fromkeys((*KEYSETS, SERVICE_KEY), ""), name
    token = JWTManager(_auth(r.container_env("user-service")), token_blacklist=InMemoryTokenBlacklist()).create_access_token("u")
    assert jwt.get_unverified_header(token)["alg"] == "HS256"


def test_dev_on_generated_files_has_keys_and_can_be_switched_to_rs256(render):
    r = render("dev", environment="development", fragments=(DEV_SECRETS,))
    assert r.container_env("user-service")["AUTH_ALGORITHM"] == "HS256"
    r = render("dev", environment="development", fragments=(DEV_SECRETS,), overrides={"AUTH_ALGORITHM": "RS256"})
    token = JWTManager(_auth(r.container_env("user-service")), token_blacklist=InMemoryTokenBlacklist()).create_access_token("u")
    peer = JWTManager(_auth(r.container_env("memory-service")), token_blacklist=InMemoryTokenBlacklist())
    assert jwt.get_unverified_header(token)["alg"] == "RS256" and peer.decode_token(token, TokenType.ACCESS).success


def test_the_dev_switch_of_the_runbook_checks_user_tokens_as_strict_does(render):
    # with exactly the lines the runbook tells a developer to set: what strict refuses must not pass in dev
    bullet, = re.findall(r"^- User tokens are signed with HS256 in dev\..*?(?=\n- |\n\n)", RUNBOOK, re.M | re.S)
    switch = dict(re.findall(r"`(AUTH_\w+)`\s+to\s+`(\w+)`", bullet))
    assert switch.get("AUTH_ALGORITHM") == "RS256"
    r = render("dev", environment="development", fragments=(DEV_SECRETS,), overrides=switch)
    issuer = JWTManager(_auth(r.container_env("user-service")), token_blacklist=InMemoryTokenBlacklist())
    token = issuer.create_access_token("synthetic-user")
    shared = r.container_env("safety-service")["AUTH_SECRET_KEY"]
    forged = jwt.encode(jwt.decode(token, options={"verify_signature": False}), shared, algorithm="HS256")
    for name in APP_SERVICES:
        manager = JWTManager(_auth(r.container_env(name)), token_blacklist=InMemoryTokenBlacklist())
        assert manager.decode_token(token, TokenType.ACCESS).success, name
        assert manager.decode_token(forged, TokenType.ACCESS).error_code == "INVALID_TOKEN", name
        assert manager.decode_token(issuer.create_service_token("safety-service", []), TokenType.SERVICE).success, name


@pytest.mark.parametrize("profile", ["dev", "strict"])
@pytest.mark.parametrize("service,name,value", [
    ("orchestrator-service", "ORCHESTRATOR_MEMORY_NODE_TIMEOUT_SECONDS", "3"),
    ("orchestrator-service", "ORCHESTRATOR_WS_MAX_FRAME_BYTES", "8192"),
    ("orchestrator-service", "ORCHESTRATOR_WS_MESSAGES_PER_MINUTE", "30"),
    ("safety-service", "LLM_ASSESSOR_TIMEOUT_SECONDS", "1.5")])
def test_the_requested_settings_are_set_and_registered(render, registry, profile, service, name, value):
    # hand-offs 208, 606 and 607, and the row that WS-11.16 asked for
    assert render(profile).services[service]["environment"].get(name) == value
    row, = (v for v in registry if v.name == name)
    assert (row.services, row.dev_default, row.strict_default) == ((service,), value, value)


# --- the generator ------------------------------------------------------------------------------------------------


def test_generated_public_keysets_match_private_keys(tmp_path):
    generate(tmp_path, with_tls=False)
    keyset = json.loads((tmp_path / "SERVICE_TOKEN_PUBLIC_KEYS_JSON").read_text(encoding="utf-8"))
    assert set(keyset) == set(APP_SERVICES)
    for name in APP_SERVICES:
        private = serialization.load_pem_private_key((tmp_path / f"SERVICE_TOKEN_PRIVATE_KEY_PEM.{name}").read_bytes(), password=None)
        public_pem = private.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
        assert keyset[name].strip() == public_pem.strip(), name
    user = _public((tmp_path / USER_KEY).read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "AUTH_PUBLIC_KEYS_JSON").read_text(encoding="utf-8")) == {_kid(user): user}
    assert (tmp_path / "AUTH_ACTIVE_KID").read_text(encoding="utf-8") == _kid(user)


# --- the render ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stored():
    """What a SOPS file holds: every value an operator supplies, the keys on one line each."""
    rows = load_registry()
    values = secret_values_for_render(rows, "strict")
    return {n: values[n].replace("\n", "\\n") for n in file_secret_sources(rows, "strict") if values[n]}


def _render(tmp_path, values):
    render_files("staging", tmp_path / "out", source=DictSource(values), apply_ownership=False, require_tmpfs=False)
    return {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "out").iterdir()}


def test_the_render_derives_the_public_keysets(tmp_path, stored):
    assert not set(KEYSETS) & set(stored)      # nobody supplies them
    files = _render(tmp_path, stored)
    for source in (USER_KEY, *SERVICE_KEYS.values()):
        assert files[source] == stored[source].replace("\\n", "\n"), source     # real line breaks, one form for every reader
    user = _public(files[USER_KEY])
    assert files["AUTH_ACTIVE_KID"] == _kid(user) and json.loads(files["AUTH_PUBLIC_KEYS_JSON"]) == {_kid(user): user}
    assert json.loads(files["SERVICE_TOKEN_PUBLIC_KEYS_JSON"]) == {n: _public(files[s]) for n, s in SERVICE_KEYS.items()}
    assert not [n for n in KEYSETS if "PRIVATE" in files[n]]
    # either form of a stored key gives the same files
    assert _render(tmp_path, {n: v.replace("\\n", "\n") for n, v in stored.items()}) == files


def test_a_retired_user_key_verifies_but_never_signs(tmp_path, stored):
    before = _render(tmp_path, stored)
    old = json.loads(before["AUTH_PUBLIC_KEYS_JSON"])
    after = _render(tmp_path, stored | {USER_KEY: generate_value("pem"), RETIRED: json.dumps(old)})
    keyset = json.loads(after["AUTH_PUBLIC_KEYS_JSON"])
    assert len(keyset) == 2 and after["AUTH_ACTIVE_KID"] not in old and old.items() <= keyset.items()
    token = KeyManager(active_kid=before["AUTH_ACTIVE_KID"], private_pem=before[USER_KEY]).sign({"sub": "synthetic"})
    verifier = KeyManager.from_settings(SimpleNamespace(algorithm="RS256", private_key_pem=None, active_kid=None,
                                                        public_keys_json=after["AUTH_PUBLIC_KEYS_JSON"]))
    assert jwt.decode(token, verifier.public_pem_for(jwt.get_unverified_header(token)["kid"]), algorithms=["RS256"])
    # without the retired entry, as after a compromise, the old key is gone
    gone = _render(tmp_path, stored | {USER_KEY: generate_value("pem")})
    assert not set(old) & set(json.loads(gone["AUTH_PUBLIC_KEYS_JSON"]))


@pytest.mark.parametrize("source", [USER_KEY, SERVICE_KEYS["safety-service"]])
def test_strict_needs_every_signing_key(tmp_path, stored, source):
    # without its key user-service would sign HS256 and every other service would refuse its tokens
    with pytest.raises(SecretMissingError) as caught:
        _render(tmp_path, {n: v for n, v in stored.items() if n != source})
    assert caught.value.names == [source] and not (tmp_path / "out").exists()


def _bad_keys():
    small = rsa.generate_private_key(public_exponent=65537, key_size=1024)  # noqa: S505 - the render must refuse it
    good = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    locked = good.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.BestAvailableEncryption(b"synthetic")).decode()
    return {"text": "synthetic-no-key", "public": _public(_pem(good)), "encrypted": locked,
            "small": _pem(small), "elliptic": _pem(ec.generate_private_key(ec.SECP256R1()))}


@pytest.mark.parametrize("source", [USER_KEY, SERVICE_KEYS["memory-service"]])
def test_the_render_refuses_what_is_no_usable_key(tmp_path, stored, source):
    for kind, value in _bad_keys().items():
        with pytest.raises(SecretRenderError, match=re.escape(source)) as caught:
            _render(tmp_path, stored | {source: value})
        assert not [line for line in value.splitlines() if line in str(caught.value)], kind
        assert not (tmp_path / "out").exists(), kind


@pytest.mark.parametrize("first,second", [(SERVICE_KEYS["safety-service"], SERVICE_KEYS["memory-service"]),
                                          (USER_KEY, SERVICE_KEYS["analytics-service"])])
def test_two_signers_never_share_a_key(tmp_path, stored, first, second):
    # with one key for two of them the holder of the one could sign as the other
    with pytest.raises(SecretRenderError) as caught:
        _render(tmp_path, stored | {second: stored[first]})
    assert first in str(caught.value) and second in str(caught.value)


def test_a_retired_entry_holds_public_user_keys_only(tmp_path, stored):
    private = _pem(rsa.generate_private_key(public_exponent=65537, key_size=2048))
    service = _public(stored[SERVICE_KEYS["safety-service"]].replace("\\n", "\n"))
    small = _public(_pem(rsa.generate_private_key(public_exponent=65537, key_size=1024)))  # noqa: S505 - as above
    for text in ("synthetic", "[]", '"synthetic"', '{"synthetic": 1}', json.dumps({"synthetic": "synthetic"}),
                 json.dumps({_kid(_public(private)): private}),        # it would be published to everybody
                 json.dumps({"synthetic": _public(private)}),          # an id that no token of this key carries
                 json.dumps({_kid(small): small}),
                 json.dumps({_kid(service): service})):                # that service could sign user tokens
        with pytest.raises(SecretRenderError, match=RETIRED) as caught:
            _render(tmp_path, stored | {RETIRED: text})
        assert "synthetic" not in str(caught.value) and "MII" not in str(caught.value)


def test_the_check_without_a_key_knows_the_names(tmp_path, stored):
    enc = "ENC[AES256_GCM,data:AAAA,iv:BBBB,tag:CCCC,type:str]"
    doc = dict.fromkeys(stored, enc) | {"sops": {"age": [{"recipient": "age1" + c * 58, "enc": "synthetic"} for c in "qe"]}}
    escrow = ["age1" + "e" * 58]
    path = tmp_path / "staging.sops.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert check_encrypted(path, escrow_recipients=escrow) == []
    own = SERVICE_KEYS["therapy-service"]
    doc = {n: v for n, v in doc.items() if n != own} | {"AUTH_PUBLIC_KEYS_JSON": enc, f"{SERVICE_KEY}.typing-error": enc}
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    problems = check_encrypted(path, escrow_recipients=escrow)
    assert len(problems) == 3 and f"{own}: missing" in problems
    assert any("AUTH_PUBLIC_KEYS_JSON" in p and "remove it" in p for p in problems)


# --- the registry -------------------------------------------------------------------------------------------------


def test_the_registry_gives_each_service_one_key_file(registry):
    rows = {v.source: v for v in registry if v.name == SERVICE_KEY}
    assert {s: v.services for s, v in rows.items()} == {s: (n,) for n, s in SERVICE_KEYS.items()}
    assert all((v.secret, v.format, v.required_in_strict) == (True, "pem", True) for v in rows.values())
    assert [secret_file_owner(registry, s) for s in rows] == [1000] * len(rows)
    user = next(v for v in registry if v.name == USER_KEY)
    assert (user.services, user.required_in_strict) == (("user-service",), True)
    for name in KEYSETS:
        row = next(v for v in registry if v.name == name)
        assert row.services == APP_SERVICES and row.derive and row.required_in_strict, name


@pytest.mark.parametrize("change", [
    {"services": ["safety-service", "memory-service"]},     # two containers would hold one key
    {"services": ["memory-service"]},
    {"name": "ANOTHER_NAME"},                               # the file is mounted under the name in front of the dot
    {"secret": False, "required_in_strict": False},
    {"source": f"{SERVICE_KEY}.Safety"}, {"source": f"{SERVICE_KEY}."}, {"source": f"{SERVICE_KEY}.../x"}])
def test_a_source_of_one_service_is_read_by_that_service_only(tmp_path, change):
    data = yaml.safe_load((REPO / "deploy/env/env-contract.yaml").read_text(encoding="utf-8"))
    row, = (v for v in data["variables"] if v.get("source") == SERVICE_KEYS["safety-service"])
    row.update(change)
    path = tmp_path / "contract.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(RegistryError):
        load_registry(path)


def test_env_example_has_no_line_for_a_key_that_an_env_file_cannot_hold():
    lines = [line for line in (REPO / ".env.example").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert not [line for line in lines if "." in line.split("=", 1)[0]]
    assert not [line for line in lines if line.split("=", 1)[0] in KEYSETS]


# --- the documentation --------------------------------------------------------------------------------------------


def test_runbook_puts_generated_signing_keys_only_into_the_sops_file():
    assert "new_signing_key AUTH_PRIVATE_KEY_PEM" in RUNBOOK and f"{SERVICE_KEY}.<service>" in RUNBOOK
    body = re.search(r"^new_signing_key\(\) \{\n(.*?)^\}$", RUNBOOK, re.M | re.S).group(1)
    assert "generate_value" in body and "sops set --value-stdin" in body
    assert not re.search(r"--out-dir|mktemp|tee|> *[/\"$]", body)     # from memory into the encrypted file
    assert "deploy/secrets/staging.sops.yaml" in RUNBOOK
    assert "generate_jwt_keys" not in RUNBOOK and ".env.prod" not in RUNBOOK


@pytest.mark.parametrize("name", ["docs/runbooks/secrets.md", "docs/STAGING-BRINGUP.md"])
def test_no_document_asks_for_a_setting_that_strict_ignores(name):
    text = (REPO / name).read_text(encoding="utf-8")
    assert not re.search(r"AUTH_(?:ALGORITHM|ACTIVE_KID|PUBLIC_KEYS_JSON)=", text)
    assert "log in again" in text


def test_whoever_names_the_dev_switch_to_rs256_names_the_legacy_setting_too(registry):
    # AUTH_ALGORITHM alone leaves dev accepting HS256 user tokens, which strict refuses
    note, = (v.notes for v in registry if v.name == "AUTH_ALGORITHM")
    for text in (note, generate_dev_env.__doc__):
        assert "RS256" in text and "AUTH_ACCEPT_LEGACY_HS256=false" in text, text
