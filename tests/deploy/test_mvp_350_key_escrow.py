"""MVP-350: key material survives the host (escrow), backups record key ids not keys, and a restore onto
mismatched keys is refused instead of producing unreadable PHI."""
import functools
import json
import os
import re
import shutil
import stat
import subprocess

import pytest
import yaml

from deploy.env.registry import (
    file_secret_sources,
    load_registry,
    secret_values_for_render,
    sources,
)
from deploy.key_escrow import export_bundle, generate_escrow_keypair, recover_bundle, verify_bundle
from deploy.key_escrow import main as escrow
from deploy.key_ids import KEY_IDS_FILE, KEY_MATERIAL, fingerprint, write_key_ids
from deploy.render_secrets import (
    DictSource,
    SecretMissingError,
    SecretRenderError,
    check_encrypted,
    render,
)
from deploy.render_secrets import main as render_cli
from tests.deploy.conftest import REPO, _scrubbed_env

BACKUP = "docker-compose.backup.yml"
RETIRED = {"ENCRYPTION_RETIRED_KEYS_JSON": json.dumps({"k0": "0a" * 32}), "AUDIT_HMAC_RETIRED_KEYS_JSON": json.dumps(["old-audit-" + "a" * 32])}
ENC = "ENC[AES256_GCM,data:AAAA,iv:BBBB,tag:CCCC,type:str]"
ESCROW, ESCROW_2, DEPLOY_KEY, FORMER = ("age1" + c * 58 for c in "ewdf")   # synthetic recipients, not real keys
LIST = REPO / "deploy/secrets/escrow-recipients.txt"
RUNBOOK = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
BACKUP_RUNBOOK = (REPO / "docs/runbooks/backup-restore.md").read_text(encoding="utf-8")
posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")


def _material():
    return {n: f"material-{n}-{'k' * 32}" for n in KEY_MATERIAL} | RETIRED


@functools.cache
def _strict_values():
    """Every value of a strict SOPS file; it holds a signing key on one line."""
    values = secret_values_for_render(load_registry(), "strict")
    return {n: values[n].replace("\n", "\\n") for n in file_secret_sources(load_registry(), "strict") if values[n]} | RETIRED


def _write_all(directory, values):
    directory.mkdir(exist_ok=True)
    for n, v in values.items():
        (directory / n).write_text(v, encoding="utf-8")
    return directory


# --- key ids ------------------------------------------------------------------------------------------------------


def test_key_ids_hold_no_key_bytes(tmp_path):
    _write_all(tmp_path, _material())
    ids_text = write_key_ids(tmp_path).read_text(encoding="utf-8")
    ids = json.loads(ids_text)
    assert set(ids) == set(_material()) | {"retired"}
    assert all(v not in ids_text for v in [*_material().values(), "0a" * 32, "old-audit-" + "a" * 32])
    assert ids["AUDIT_HMAC_KEY"] == fingerprint("AUDIT_HMAC_KEY", _material()["AUDIT_HMAC_KEY"])


def test_every_secret_is_key_material_or_known_to_protect_no_stored_data(registry):
    # a new secret has to be put into one of the two: forgotten key material would be escrowed by nobody
    replaceable = {"AUTH_SECRET_KEY", "AUTH_RETIRED_PUBLIC_KEYS_JSON", "POSTGRES_PASSWORD", "POSTGRES_SUPERUSER_PASSWORD",
                   "POSTGRES_MIGRATOR_PASSWORD", "REDIS_PASSWORD", "GOOGLE_OAUTH_CLIENT_SECRET", "WEAVIATE_API_KEY", "EMAIL_SMTP_USERNAME",
                   "EMAIL_SMTP_PASSWORD", "SMS_AUTH_TOKEN", "ALERTMANAGER_SMTP_PASSWORD", "BASIC_AUTH_HASH", "GRAFANA_ADMIN_PASSWORD"}
    assert set(KEY_MATERIAL) == set(file_secret_sources(registry, "strict")) - replaceable
    assert {"ENCRYPTION_MASTER_KEY", "AUDIT_HMAC_RETIRED_KEYS_JSON", "BACKUP_ENCRYPTION_KEY",
            "SERVICE_TOKEN_PRIVATE_KEY_PEM.safety-service"} <= set(KEY_MATERIAL)


def test_a_key_id_depends_on_the_name_and_the_value():
    assert re.fullmatch(r"[0-9a-f]{16}", fingerprint("A", "x"))
    assert len({fingerprint("A", "x"), fingerprint("B", "x"), fingerprint("A", "y")}) == 3
    # one key, as SOPS holds it (one line) and as its file holds it
    assert fingerprint("AUTH_PRIVATE_KEY_PEM", "-----BEGIN-----\\nabc\\n") == fingerprint("AUTH_PRIVATE_KEY_PEM", "-----BEGIN-----\nabc")


def test_an_empty_optional_key_has_an_empty_id(tmp_path):
    _write_all(tmp_path, _material() | dict.fromkeys(RETIRED, ""))
    ids = json.loads(write_key_ids(tmp_path).read_text(encoding="utf-8"))
    assert {n for n, v in ids.items() if not v} == {*RETIRED, "retired"} and ids["retired"] == []


def test_a_retired_key_has_the_id_that_it_had_when_it_was_in_use(tmp_path):
    # so that a restore can tell that this host still opens an older backup
    old = _material()
    _write_all(tmp_path, old | {"ENCRYPTION_MASTER_KEY": "0b" * 32, "AUDIT_HMAC_KEY": "new-audit-" + "b" * 32,
                                "ENCRYPTION_RETIRED_KEYS_JSON": json.dumps({"k1": old["ENCRYPTION_MASTER_KEY"]}),
                                "AUDIT_HMAC_RETIRED_KEYS_JSON": json.dumps([old["AUDIT_HMAC_KEY"]])})
    ids = json.loads(write_key_ids(tmp_path).read_text(encoding="utf-8"))
    master, audit = (fingerprint(n, old[n]) for n in ("ENCRYPTION_MASTER_KEY", "AUDIT_HMAC_KEY"))
    assert set(ids["retired"]) == {f"ENCRYPTION_MASTER_KEY/k1/{master}", f"AUDIT_HMAC_KEY/{audit}"}
    assert ids["ENCRYPTION_MASTER_KEY"] != master


@pytest.mark.parametrize("name,value", [
    ("ENCRYPTION_RETIRED_KEYS_JSON", "{oops-synthetic"), ("ENCRYPTION_RETIRED_KEYS_JSON", '["oops-synthetic"]'),
    ("ENCRYPTION_RETIRED_KEYS_JSON", json.dumps({"k1": 7})),
    ("ENCRYPTION_RETIRED_KEYS_JSON", json.dumps({'oops "synthetic': "0a" * 32})),         # it would break the manifest
    ("ENCRYPTION_RETIRED_KEYS_JSON", json.dumps({"oops-synthetic-" + "0" * 40: "k1"})),   # the id and the key swapped
    ("ENCRYPTION_RETIRED_KEYS_JSON", json.dumps({"oops-synthetic": "k1"})),               # a short key: the id would be printed
    ("AUDIT_HMAC_RETIRED_KEYS_JSON", '{"a": "oops-synthetic"}'), ("AUDIT_HMAC_RETIRED_KEYS_JSON", "[1]")])
def test_a_retired_key_file_that_cannot_be_read_is_refused_without_its_content(tmp_path, name, value):
    _write_all(tmp_path, _material() | {name: value})
    with pytest.raises(ValueError, match=name) as caught:
        write_key_ids(tmp_path)
    assert "oops" not in str(caught.value) and (caught.value.__suppress_context__ or not caught.value.__context__)
    assert not (tmp_path / KEY_IDS_FILE).exists()


# --- both writers -------------------------------------------------------------------------------------------------


def _render(out, values):
    return render("production", out, source=DictSource(values), apply_ownership=False, require_tmpfs=False)


def test_every_render_writes_the_ids_of_its_own_keys(tmp_path):
    _render(tmp_path / "s", _strict_values())
    first = json.loads((tmp_path / "s" / KEY_IDS_FILE).read_text(encoding="utf-8"))
    assert first["ENCRYPTION_MASTER_KEY"] == fingerprint("ENCRYPTION_MASTER_KEY", _strict_values()["ENCRYPTION_MASTER_KEY"])
    if os.name == "posix":
        assert stat.S_IMODE((tmp_path / "s" / KEY_IDS_FILE).stat().st_mode) == 0o400
    _render(tmp_path / "s", _strict_values() | {"ENCRYPTION_MASTER_KEY": "0c" * 32})
    second = json.loads((tmp_path / "s" / KEY_IDS_FILE).read_text(encoding="utf-8"))
    assert {n for n in first if first[n] != second[n]} == {"ENCRYPTION_MASTER_KEY"}


def test_a_render_with_a_broken_retired_key_file_keeps_the_previous_one(tmp_path):
    _render(tmp_path / "s", _strict_values())
    before = {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()}
    with pytest.raises(SecretRenderError, match="ENCRYPTION_RETIRED_KEYS_JSON"):
        _render(tmp_path / "s", _strict_values() | {"ENCRYPTION_RETIRED_KEYS_JSON": "{oops"})
    assert {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()} == before and [p.name for p in tmp_path.iterdir()] == ["s"]


def test_the_ids_belong_to_root_like_the_files_of_the_other_root_readers(tmp_path, monkeypatch):
    monkeypatch.setattr("deploy.render_secrets._filesystem_type", lambda path: "tmpfs")
    given = {}
    monkeypatch.setattr("deploy.render_secrets.os.chown", lambda path, uid, gid: given.update({path.name: (uid, gid)}), raising=False)
    render("production", tmp_path / "s", source=DictSource(_strict_values()), apply_ownership=True, require_tmpfs=True)
    assert given[KEY_IDS_FILE] == (0, 0)


def test_the_dev_generator_writes_the_ids_too(tmp_path):
    from deploy.env.generate_dev_env import generate
    assert KEY_IDS_FILE in generate(tmp_path, with_tls=False)
    for _ in range(2):
        ids = json.loads((tmp_path / KEY_IDS_FILE).read_text(encoding="utf-8"))
        assert {n: ids[n] for n in KEY_MATERIAL if ids[n]} == {
            n: fingerprint(n, (tmp_path / n).read_text(encoding="utf-8")) for n in KEY_MATERIAL if n not in RETIRED}
        generate(tmp_path, with_tls=False, rotate=True)


# --- the escrow bundle --------------------------------------------------------------------------------------------


def test_escrow_round_trip_and_no_plaintext(tmp_path):
    private_pem, public_pem = generate_escrow_keypair()
    material = _material()
    names = export_bundle(DictSource(material), "production", public_pem, tmp_path / "escrow.bundle")
    raw = (tmp_path / "escrow.bundle").read_bytes()
    assert set(names) == set(material) and all(v.encode() not in raw for v in material.values())
    ids = {n: fingerprint(n, v) for n, v in material.items()}
    assert set(verify_bundle(tmp_path / "escrow.bundle", private_pem, ids)) == set(material)
    assert recover_bundle(tmp_path / "escrow.bundle", private_pem) == material
    header = json.loads(raw)
    assert set(header) == {"version", "environment", "created_at", "recipient_fingerprint", "ephemeral_public", "nonce", "ciphertext"}
    assert header["environment"] == "production"


def test_escrow_verify_detects_a_rotated_key(tmp_path):
    private_pem, public_pem = generate_escrow_keypair()
    material = _material()
    export_bundle(DictSource(material), "production", public_pem, tmp_path / "b")
    ids = {n: fingerprint(n, v) for n, v in material.items()}
    ids["ENCRYPTION_MASTER_KEY"] = "0" * 16
    with pytest.raises(ValueError, match="ENCRYPTION_MASTER_KEY"):
        verify_bundle(tmp_path / "b", private_pem, ids)


def test_escrow_verify_needs_every_key_that_the_host_uses(tmp_path):
    private_pem, public_pem = generate_escrow_keypair()
    material = _material()
    without = {n: v for n, v in material.items() if n != "ENCRYPTION_RETIRED_KEYS_JSON"}    # optional, so the export goes through
    assert "ENCRYPTION_RETIRED_KEYS_JSON" not in export_bundle(DictSource(without), "production", public_pem, tmp_path / "b")
    ids = {n: fingerprint(n, v) for n, v in material.items()}
    with pytest.raises(ValueError, match="ENCRYPTION_RETIRED_KEYS_JSON"):
        verify_bundle(tmp_path / "b", private_pem, ids)
    assert verify_bundle(tmp_path / "b", private_pem, ids | {"ENCRYPTION_RETIRED_KEYS_JSON": "", "retired": []})
    for nothing in ({}, {"retired": []}, {"ENCRYPTION_MASTER_KEY": ""}):         # nothing was compared, so nothing is proved
        with pytest.raises(ValueError, match="no key id"):
            verify_bundle(tmp_path / "b", private_pem, nothing)


def test_a_bundle_fits_the_ids_that_the_render_of_the_same_file_wrote(tmp_path):
    # SOPS holds a signing key on one line, its rendered file has line breaks
    private_pem, public_pem = generate_escrow_keypair()
    assert "\\n" in _strict_values()["AUTH_PRIVATE_KEY_PEM"]
    _render(tmp_path / "s", _strict_values())
    export_bundle(DictSource(_strict_values()), "production", public_pem, tmp_path / "b")
    ids = json.loads((tmp_path / "s" / KEY_IDS_FILE).read_text(encoding="utf-8"))
    assert set(verify_bundle(tmp_path / "b", private_pem, ids)) == set(KEY_MATERIAL)


DELETED = ("FERNET_FIELD_KEY", "FERNET_TOKEN_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY")


def test_a_bundle_fits_a_backup_from_before_the_three_keys_were_deleted(tmp_path):
    """WS-12.13: an export cannot hold them any more, so a refusal would ask for a new bundle for ever. Every other key still counts."""
    private_pem, public_pem = generate_escrow_keypair()
    material = _material()
    export_bundle(DictSource(material), "production", public_pem, tmp_path / "b")
    ids = {n: fingerprint(n, v) for n, v in material.items()}
    older = dict.fromkeys(DELETED, "0" * 16)
    assert set(verify_bundle(tmp_path / "b", private_pem, older | ids)) == set(material)       # it claims none of the three
    for name, wrong in (("ENCRYPTION_SEARCH_HASH_SALT", older | ids | {"ENCRYPTION_SEARCH_HASH_SALT": "0" * 16}),
                        ("SOME_OTHER_KEY", older | ids | {"SOME_OTHER_KEY": "0" * 16})):
        with pytest.raises(ValueError, match=f"present key of {name};"):
            verify_bundle(tmp_path / "b", private_pem, wrong)
    with pytest.raises(ValueError, match="no key id"):                                         # nothing was compared
        verify_bundle(tmp_path / "b", private_pem, older)


def test_the_restore_and_the_escrow_check_leave_out_the_same_three_keys():
    from deploy.key_escrow import DELETED_KEYS
    script = (REPO / "deploy/backup/solace-restore.sh").read_text(encoding="utf-8")
    lists = re.findall(r"(FERNET_TOKEN_KEY[A-Z_ |]*)\)", script)
    assert len(lists) == 2 and all(set(names.split(" | ")) == DELETED_KEYS == set(DELETED) for names in lists)
    assert not DELETED_KEYS & set(KEY_MATERIAL)


@pytest.mark.parametrize("fault", ["identity", "environment", "created_at", "ciphertext", "ephemeral_public", "no-json", "no-key"])
def test_a_bundle_of_another_identity_or_a_changed_one_is_refused(tmp_path, fault):
    private_pem, public_pem = generate_escrow_keypair()
    material, path = _material(), tmp_path / "b"
    export_bundle(DictSource(material), "production", public_pem, path)
    if fault == "identity":
        private_pem, _ = generate_escrow_keypair()
    elif fault == "no-key":
        private_pem = b"oops-synthetic"
    elif fault == "no-json":
        path.chmod(0o600)
        path.write_text("oops-synthetic", encoding="utf-8")
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc[fault] = {"environment": "staging", "created_at": "2020-01-01T00:00:00Z"}.get(fault) or "AAAA" + doc[fault][4:]
        path.chmod(0o600)
        path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        verify_bundle(path, private_pem, {n: fingerprint(n, v) for n, v in material.items()})
    assert fault != "identity" or "another identity" in str(caught.value)     # the custodian takes the other key, not a new bundle
    assert "oops" not in str(caught.value) and "material-" not in str(caught.value)


def test_an_export_is_complete_new_and_private(tmp_path):
    _, public_pem = generate_escrow_keypair()
    material = _material()
    with pytest.raises(SecretMissingError) as caught:       # a bundle without the master key would give false safety
        export_bundle(DictSource(material | {"ENCRYPTION_MASTER_KEY": " "}), "production", public_pem, tmp_path / "b")
    assert caught.value.names == ["ENCRYPTION_MASTER_KEY"] and not (tmp_path / "b").exists()
    with pytest.raises(ValueError):
        export_bundle(DictSource(material), "development", public_pem, tmp_path / "b")
    export_bundle(DictSource(material), "production", public_pem, tmp_path / "b")
    before = (tmp_path / "b").read_bytes()
    with pytest.raises(FileExistsError):                    # the last good bundle stays
        export_bundle(DictSource(material), "production", public_pem, tmp_path / "b")
    assert (tmp_path / "b").read_bytes() == before
    if os.name == "posix":
        assert stat.S_IMODE((tmp_path / "b").stat().st_mode) == 0o400


@pytest.fixture
def escrow_cli(tmp_path, monkeypatch, capsys):
    """The command with values in memory instead of a SOPS file; returns ``run(*args) -> (exit code, what it printed)``."""
    material = _material()
    monkeypatch.setattr("deploy.key_escrow._build_source", lambda path: DictSource(material))
    monkeypatch.setattr("deploy.key_escrow._filesystem_type", lambda path: "tmpfs")

    def run(*args):
        code = escrow([str(a) for a in args])
        out = capsys.readouterr()
        shown = out.out + out.err
        assert not [n for n, v in material.items() if v in shown] and "PRIVATE KEY" not in shown
        return code, shown
    return run


def test_the_escrow_command_makes_exports_verifies_and_recovers(tmp_path, escrow_cli):
    private, public, bundle = tmp_path / "escrow.pem", tmp_path / "escrow.pub.pem", tmp_path / "b"
    code, shown = escrow_cli("keygen", "--identity", private, "--public", public)
    assert code == 0 and str(private) in shown
    assert b"PRIVATE" in private.read_bytes() and b"PRIVATE" not in public.read_bytes()
    if os.name == "posix":
        assert stat.S_IMODE(private.stat().st_mode) == 0o400
    before = private.read_bytes()
    assert escrow_cli("keygen", "--identity", private, "--public", tmp_path / "other")[0] == 1 and private.read_bytes() == before
    sops_file = tmp_path / "staging.sops.yaml"
    code, shown = escrow_cli("export", "--env", "staging", "--sops-file", sops_file, "--recipient", public, "--out", bundle)
    assert code == 0 and "ENCRYPTION_MASTER_KEY" in shown
    assert escrow_cli("export", "--env", "production", "--sops-file", sops_file, "--recipient", public, "--out", tmp_path / "x")[0] == 1
    ids = {n: fingerprint(n, v) for n, v in _material().items()}
    # the ids of the host, or the manifest of any backup
    for doc in (ids, {"backup_id": "x", "key_ids": ids}):
        (tmp_path / "ids.json").write_text(json.dumps(doc), encoding="utf-8")
        code, shown = escrow_cli("verify", "--bundle", bundle, "--identity", private, "--key-ids", tmp_path / "ids.json")
        assert code == 0 and "ENCRYPTION_MASTER_KEY" in shown
        assert "no longer has" not in shown
    (tmp_path / "ids.json").write_text(json.dumps({"key_ids": ids | dict.fromkeys(DELETED, "0" * 16)}), encoding="utf-8")
    code, shown = escrow_cli("verify", "--bundle", bundle, "--identity", private, "--key-ids", tmp_path / "ids.json")
    fits, _, left_out = shown.partition("no longer has")
    assert code == 0 and not [n for n in DELETED if n in fits] and ", ".join(DELETED) in left_out       # said, not passed over
    (tmp_path / "ids.json").write_text(json.dumps(ids | {"ENCRYPTION_SEARCH_HASH_SALT": "0" * 16}), encoding="utf-8")
    code, shown = escrow_cli("verify", "--bundle", bundle, "--identity", private, "--key-ids", tmp_path / "ids.json")
    assert code == 1 and "ENCRYPTION_SEARCH_HASH_SALT" in shown and "ENCRYPTION_MASTER_KEY" not in shown
    code, _ = escrow_cli("recover", "--bundle", bundle, "--identity", private, "--out", tmp_path / "plain.json")
    assert code == 0 and json.loads((tmp_path / "plain.json").read_text(encoding="utf-8")) == _material()
    if os.name == "posix":
        assert stat.S_IMODE((tmp_path / "plain.json").stat().st_mode) == 0o400


def test_the_escrow_command_never_writes_plaintext_to_a_disk(tmp_path, escrow_cli, monkeypatch):
    private, public = tmp_path / "i", tmp_path / "p"
    escrow_cli("keygen", "--identity", private, "--public", public)
    escrow_cli("export", "--env", "staging", "--sops-file", tmp_path / "staging.sops.yaml", "--recipient", public, "--out", tmp_path / "b")
    monkeypatch.setattr("deploy.key_escrow._filesystem_type", lambda path: "ext4")
    code, shown = escrow_cli("recover", "--bundle", tmp_path / "b", "--identity", private, "--out", tmp_path / "plain.json")
    assert code == 1 and "tmpfs" in shown and not (tmp_path / "plain.json").exists()


@posix_only
def test_the_escrow_command_refuses_an_identity_that_others_can_read(tmp_path, escrow_cli):
    escrow_cli("keygen", "--identity", tmp_path / "i", "--public", tmp_path / "p")
    (tmp_path / "i").chmod(0o644)
    code, shown = escrow_cli("recover", "--bundle", tmp_path / "b", "--identity", tmp_path / "i", "--out", tmp_path / "x")
    assert code == 1 and "permissions" in shown


@pytest.mark.parametrize("args", [[], ["export"], ["nonsense"], ["export", "--env", "development"]])
def test_escrow_usage_errors(escrow_cli, args):
    assert escrow_cli(*args)[0] == 2


# --- the recipients of the SOPS file ------------------------------------------------------------------------------


def _sops_file(path, recipients, **sops):
    rows = sources(load_registry(), "strict")
    doc = {s: ENC for s in file_secret_sources(load_registry(), "strict") if any(r.required_in_strict for r in rows[s])}
    doc["sops"] = {"age": [{"recipient": r, "enc": "synthetic"} for r in recipients]} | sops
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def test_every_environment_file_is_also_encrypted_to_escrow(tmp_path):
    path = tmp_path / "production.sops.yaml"

    def problems(recipients, escrow_recipients=(ESCROW,)):
        return check_encrypted(_sops_file(path, recipients), escrow_recipients=escrow_recipients)
    assert any("escrow" in p for p in problems([DEPLOY_KEY]))
    assert any("deploy recipient" in p for p in problems([ESCROW]))
    assert problems([DEPLOY_KEY, ESCROW]) == []
    both = (ESCROW, ESCROW_2)
    assert problems([DEPLOY_KEY, ESCROW], both) != [] and problems([DEPLOY_KEY, *both], both) == []


def test_the_check_without_an_escrow_list_never_passes(tmp_path):
    problem, = check_encrypted(_sops_file(tmp_path / "production.sops.yaml", [DEPLOY_KEY]))
    assert "escrow" in problem


@pytest.mark.parametrize("others", [(FORMER,), (FORMER, "age1" + "x" * 58)])
def test_a_file_that_somebody_else_can_open_is_refused(tmp_path, others):
    # a former custodian, whose line went out of the list without `updatekeys`
    path = _sops_file(tmp_path / "production.sops.yaml", [DEPLOY_KEY, *others, ESCROW])
    problem, = check_encrypted(path, escrow_recipients=[ESCROW])            # which one is the deploy key is not known here
    assert all(r in problem for r in (DEPLOY_KEY, *others)) and ESCROW not in problem
    problems = check_encrypted(path, escrow_recipients=[ESCROW], deploy_recipient=DEPLOY_KEY)
    assert len(problems) == len(others) and all(DEPLOY_KEY not in p for p in problems)
    assert all(any(r in p for p in problems) for r in others)


def test_a_former_custodian_does_not_stand_in_for_the_deploy_key(tmp_path):
    path = _sops_file(tmp_path / "production.sops.yaml", [FORMER, ESCROW, ESCROW_2])
    problems = check_encrypted(path, escrow_recipients=[ESCROW, ESCROW_2], deploy_recipient=DEPLOY_KEY)
    assert len(problems) == 2 and any(FORMER in p for p in problems) and any(DEPLOY_KEY in p for p in problems)


@pytest.mark.parametrize("kind", ["pgp", "kms", "gcp_kms", "azure_kv", "hc_vault", "key_groups"])
def test_a_file_that_opens_with_another_kind_of_key_is_refused(tmp_path, kind):
    path = tmp_path / "production.sops.yaml"
    problem, = check_encrypted(_sops_file(path, [DEPLOY_KEY, ESCROW], **{kind: [{"enc": "synthetic"}]}), escrow_recipients=[ESCROW])
    assert kind in problem
    assert check_encrypted(_sops_file(path, [DEPLOY_KEY, ESCROW], **{kind: []}), escrow_recipients=[ESCROW]) == []   # as older versions write it


def _rules(directory, *rules):
    """The .sops.yaml of a directory; a rule is ``(environment, recipients)``, as the runbook writes it."""
    (directory / ".sops.yaml").write_text(yaml.safe_dump({"creation_rules": [
        {"path_regex": rf"{env}\.sops\.yaml$", "age": ",".join(recipients)} for env, recipients in rules]}), encoding="utf-8")


def test_the_check_takes_the_deploy_key_from_the_creation_rule_of_the_environment(tmp_path, capsys):
    path = tmp_path / "staging.sops.yaml"
    (tmp_path / "escrow-recipients.txt").write_text(f"{ESCROW}\n{ESCROW_2}\n", encoding="utf-8")
    _rules(tmp_path, ("production", [FORMER, ESCROW, ESCROW_2]), ("staging", [DEPLOY_KEY, ESCROW, ESCROW_2]))
    for recipients, named in (([DEPLOY_KEY, ESCROW, ESCROW_2], []), ([DEPLOY_KEY, FORMER, ESCROW, ESCROW_2], [FORMER]),
                              ([FORMER, ESCROW, ESCROW_2], [FORMER, DEPLOY_KEY])):
        assert _cli_check(_sops_file(path, recipients)) == (1 if named else 0)
        err = capsys.readouterr().err
        assert [r for r in (FORMER, DEPLOY_KEY, ESCROW, ESCROW_2) if r in err] == named


@pytest.mark.parametrize("rule", [None, "oops: [", "oops", "creation_rules: oops", [], [{"path_regex": "production", "age": DEPLOY_KEY}],
                                  [{"path_regex": "(oops", "age": DEPLOY_KEY}], [{"age": ESCROW}], [{"age": f"{DEPLOY_KEY},{FORMER},{ESCROW}"}],
                                  [{"key_groups": [{"age": [DEPLOY_KEY]}]}], [{"age": 7}], [{"age": ["oops-synthetic", ESCROW]}]], ids=str)
def test_a_creation_rule_without_exactly_one_deploy_key_stops_the_check(tmp_path, capsys, rule):
    (tmp_path / "escrow-recipients.txt").write_text(f"{ESCROW}\n", encoding="utf-8")
    if rule is not None:
        (tmp_path / ".sops.yaml").write_text(rule if isinstance(rule, str) else yaml.safe_dump({"creation_rules": rule}), encoding="utf-8")
    assert _cli_check(_sops_file(tmp_path / "staging.sops.yaml", [DEPLOY_KEY, ESCROW])) == 1
    err = capsys.readouterr().err
    assert ".sops.yaml" in err and "deploy key" in err and "oops" not in err


@pytest.mark.parametrize("rule", [{"age": [DEPLOY_KEY, ESCROW]}, {"path_regex": "", "age": f"{ESCROW}, {DEPLOY_KEY}"}], ids=["list", "every-file"])
def test_the_creation_rule_is_read_as_sops_reads_it(tmp_path, rule):
    (tmp_path / "escrow-recipients.txt").write_text(f"{ESCROW}\n", encoding="utf-8")
    (tmp_path / ".sops.yaml").write_text(yaml.safe_dump({"creation_rules": [rule, {"age": FORMER}]}), encoding="utf-8")     # the first one counts
    assert _cli_check(_sops_file(tmp_path / "staging.sops.yaml", [DEPLOY_KEY, ESCROW])) == 0


def _cli_check(path, *args):
    return render_cli(["--check", "--env", "staging", "--sops-file", str(path), *map(str, args)])


@pytest.mark.parametrize("text,says", [
    (None, "cannot be read"), ("", "no escrow recipient"), ("# only a comment\n\n", "no escrow recipient"),
    (f"{ESCROW}\noops-synthetic\n", "line 2"), (f"{ESCROW} {ESCROW_2}\n", "line 1"), (f"{ESCROW}\n{ESCROW}\n", "line 2")],
    ids=["missing", "empty", "comments", "garbage", "two-on-a-line", "twice"])
def test_a_missing_empty_or_broken_escrow_list_stops_the_check(tmp_path, capsys, text, says):
    path = _sops_file(tmp_path / "staging.sops.yaml", [DEPLOY_KEY, ESCROW])
    if text is not None:
        (tmp_path / "escrow-recipients.txt").write_text(text, encoding="utf-8")
    assert _cli_check(path) == 1
    out = capsys.readouterr()
    assert says in out.err and "escrow-recipients.txt" in out.err and "oops" not in out.out + out.err


def test_the_check_reads_the_list_beside_the_file_or_the_one_it_is_given(tmp_path):
    path = _sops_file(tmp_path / "staging.sops.yaml", [DEPLOY_KEY, ESCROW])
    (tmp_path / "escrow-recipients.txt").write_text(f"# custodian 1\n{ESCROW}\n", encoding="utf-8")
    (tmp_path / "other.txt").write_text(f"{ESCROW_2}\r\n", encoding="utf-8")
    _rules(tmp_path, ("staging", [DEPLOY_KEY, ESCROW]))
    assert _cli_check(path) == 0
    assert _cli_check(path, "--escrow-recipients", tmp_path / "other.txt") == 1
    old = tmp_path / "history/staging/20261224T000000Z.sops.yaml"      # an earlier version has the same list
    old.parent.mkdir(parents=True)
    shutil.copy(path, old)
    _rules(tmp_path, ("staging", [FORMER, ESCROW]))                     # it may have the deploy key of its own time
    assert _cli_check(old) == 0 and _cli_check(path) == 1


def test_the_list_belongs_to_the_check_only(tmp_path, capsys):
    assert render_cli(["--env", "staging", "--sops-file", str(tmp_path / "staging.sops.yaml"), "--out", str(tmp_path / "s"),
                       "--escrow-recipients", "x"]) == 2


def test_the_committed_list_stops_every_shipment_until_the_owner_fills_it(tmp_path, capsys):
    # X-07: the recipients are the owner's; until then no strict file passes, and the text says what is missing
    lines = LIST.read_text(encoding="utf-8").splitlines()
    given = [line for line in lines if line.strip() and not line.startswith("#")]
    assert all(re.fullmatch(r"age1[02-9ac-hj-np-z]+", line) for line in given)
    (tmp_path / LIST.name).write_text("\n".join(line for line in lines if line not in given) + "\n", encoding="utf-8")
    assert _cli_check(_sops_file(tmp_path / "staging.sops.yaml", [DEPLOY_KEY])) == 1
    err = capsys.readouterr().err
    assert "no escrow recipient" in err and "owner" in err and "docs/runbooks/secrets.md" in err


# --- compose ------------------------------------------------------------------------------------------------------


def test_the_backup_containers_see_the_key_ids_and_no_further_key(render):
    r = render("strict", fragments=[BACKUP], profiles=["restore", "ops"], overrides={"ENCRYPTION_KEY_ID": "k7"})
    for name in ("pg-backup", "pg-restore", "backup"):
        mount, = (c for c in r.services[name]["configs"] if c["source"] == KEY_IDS_FILE)
        assert mount["target"] == f"/run/solace/{KEY_IDS_FILE}", name        # not among the secrets
        assert r.container_env(name)["ENCRYPTION_KEY_ID"] == "k7", name
        assert set(r.secret_mounts(name)) & set(KEY_MATERIAL) == {"BACKUP_ENCRYPTION_KEY"}, name
    assert r.config["configs"][KEY_IDS_FILE]["file"].endswith(f"/secrets/{KEY_IDS_FILE}") and r.missing_secret_files() == []
    assert not [n for n, s in r.services.items() if n not in ("pg-backup", "pg-restore", "backup")
                and KEY_IDS_FILE in {c["source"] for c in s.get("configs") or []}]


# --- the runbooks -------------------------------------------------------------------------------------------------


def _section(text, heading):
    return re.split(r"\n#{2,3} ", text.split(f"\n### {heading}\n", 1)[1], maxsplit=1)[0]


def test_the_runbook_describes_the_escrow_ceremony():
    text = " ".join(_section(RUNBOOK, "Escrow").split())
    for needle in ("two custodians", "offline", "deploy/secrets/escrow-recipients.txt", "after every rotation", "deploy.key_escrow export",
                   "deploy.key_escrow verify", "deploy.key_escrow recover", "updatekeys", "X-07", "35 days"):
        assert needle in text, needle
    leaves = " ".join(re.search(r"\*\*When a custodian leaves.*?(?=\n\*\*When|\Z)", _section(RUNBOOK, "Escrow"), re.S)[0].split())
    for needle in ("every environment", "Rotate every value", "#re-key-after-a-compromise", "offline media", "destroyed"):
        assert needle in leaves, needle
    check = text.split("**4. Each custodian checks the bundle**", 1)[1].split("**When", 1)[0]
    for needle in ("from before WS-12.13", "names keys that this release no longer has", *DELETED):     # what verify says about an older backup
        assert needle in check, needle
    rotate = " ".join(_section(RUNBOOK, "Rotate a secret").split())
    assert "new escrow bundle" in rotate


def test_the_backup_runbook_says_what_a_key_mismatch_needs():
    row = next(line for line in BACKUP_RUNBOOK.splitlines() if line.startswith("| `3` |"))
    assert "WS-03.10" not in row and "key" in row
    text = " ".join(BACKUP_RUNBOOK.split())
    for needle in ("key material does not match backup manifest", "--accept-key-mismatch", "manifest.json", "ENCRYPTION_RETIRED_KEYS_JSON"):
        assert needle in text, needle


# --- real sops and age --------------------------------------------------------------------------------------------


def _bash_blocks(heading):
    return re.findall(r"^```bash\n(.*?)^```$", _section(RUNBOOK, heading), re.M | re.S)


@pytest.fixture
def operator(_sops_tools_image, tmp_path):
    """``operator(start, script) -> CompletedProcess``: ``script`` in the shell that the block ``start`` of the runbook opens, on a copy
    of deploy/ and as a user who is not root, like the operator of a workstation. Only the image name and the terminal differ."""
    uid = os.getuid() or 1000
    tree, keys = tmp_path / "src", tmp_path / "solace-keys"
    shutil.copytree(REPO / "deploy", tree / "deploy", ignore=shutil.ignore_patterns("__pycache__", "*.sops.yaml", ".sops.yaml", "history"))
    (tree / "deploy/secrets/escrow-recipients.txt").write_text("# none yet\n", encoding="utf-8")
    keys.mkdir(mode=0o700)

    def run(start, script):
        command = start[start.index("docker run "):]
        for old, new in ((" -it ", " -i "), (" solace/sops-tools bash", f" {_sops_tools_image} bash")):
            assert old in command, command
            command = command.replace(old, new)
        for path in (tree, keys, *tree.rglob("*"), *keys.rglob("*")) if os.getuid() == 0 else ():
            os.chown(path, uid, uid)
        return subprocess.run(["bash", "-c", f"id() {{ echo {uid}; }}\n{command}"], cwd=tree, env=_scrubbed_env() | {"HOME": str(tmp_path)},  # noqa: S603, S607
                              input=f"set -eu\nmain() {{\n{script}\n}}\nmain < /dev/null\n", capture_output=True, text=True, timeout=300, check=False)
    return run


NEW_FILE = """
    export SOPS_AGE_KEY_FILE=/keys/staging.agekey
    age-keygen -o "$SOPS_AGE_KEY_FILE" 2>/dev/null && chmod 0400 "$SOPS_AGE_KEY_FILE"
    RECIPIENTS=$(age-keygen -y "$SOPS_AGE_KEY_FILE")
    for custodian in $CUSTODIANS; do
      age-keygen -o /keys/$custodian.agekey 2>/dev/null
      RECIPIENTS=$RECIPIENTS,$(age-keygen -y /keys/$custodian.agekey)
    done
    printf 'creation_rules:\\n  - path_regex: staging\\\\.sops\\\\.yaml$\\n    age: %s\\n' "$RECIPIENTS" > deploy/secrets/.sops.yaml
    sops --config deploy/secrets/.sops.yaml encrypt --filename-override deploy/secrets/staging.sops.yaml /keys/plain.yaml > deploy/secrets/staging.sops.yaml
    rm /keys/plain.yaml
"""


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_escrow_commands_of_the_runbook_work_and_each_way_back_opens(operator, sops_tools, tmp_path):
    """The operator's and custodians' blocks as they stand in docs/runbooks/secrets.md, each in the shell that the runbook starts, on
    throwaway keys: a file that knows only the deploy key gets the two custodians, one custodian's key alone renders it, and a bundle
    rebuilds the key material."""
    start = _bash_blocks("Create the file of an environment")[0]
    custodian, add, export, verify, *_, start_with_memory, recover = _bash_blocks("Escrow")
    new_deploy_key = _bash_blocks("Re-key after a compromise")[0]
    assert "docker run" in start_with_memory and "--tmpfs" in start_with_memory
    (tmp_path / "solace-keys/plain.yaml").write_text(yaml.safe_dump(_strict_values()), encoding="utf-8")     # synthetic, throwaway
    shown = []

    def step(res):
        assert res.returncode == 0, res.stderr[-3000:]
        shown.append(res.stdout + res.stderr)

    check = "python -m deploy.render_secrets --check --env staging --sops-file deploy/secrets/staging.sops.yaml"
    step(operator(start, "\n".join([
        "CUSTODIANS=", NEW_FILE, f"if {check}; then exit 9; fi",
        custodian, "mv /keys/escrow.agekey /keys/first.agekey; mv /keys/escrow.pem /keys/first.pem; mv /keys/escrow.pub.pem /keys/first.pub.pem",
        custodian, "cp /keys/escrow.pub.pem /keys/second.pub.pem", "age-keygen -y /keys/first.agekey >> deploy/secrets/escrow-recipients.txt",
        "age-keygen -y /keys/escrow.agekey >> deploy/secrets/escrow-recipients.txt", add, check, export])))
    render_it = "python -m deploy.render_secrets --env staging --sops-file /work/src/deploy/secrets/staging.sops.yaml --out /run/secrets/staging"
    step(sops_tools("\n".join([         # the host renders as root
        "set -eu", f"SOPS_AGE_KEY_FILE=/work/solace-keys/staging.agekey {render_it}",
        "cat /run/secrets/staging/key-ids.json > /work/solace-keys/key-ids.json; chmod 0644 /work/solace-keys/key-ids.json",
        "rm -rf /run/secrets/staging",   # the operator's key is lost: one custodian is enough
        f"SOPS_AGE_KEY_FILE=/work/solace-keys/first.agekey {render_it}",
        "cmp /run/secrets/staging/key-ids.json /work/solace-keys/key-ids.json"]), work=tmp_path))
    step(operator(start, verify))
    (tmp_path / "src/deploy/secrets/staging.sops.yaml").unlink()         # the file is lost as well, .sops.yaml with the lost key is not
    (tmp_path / "solace-keys/staging.agekey").unlink()
    step(operator(start_with_memory, "\n".join([
        new_deploy_key, recover,
        "for c in first staging-2; do",
        "  SOPS_AGE_KEY_FILE=/keys/$c.agekey sops decrypt --output-type json deploy/secrets/staging.sops.yaml > /keys/recovered.json; done",
        "ls -A /plain > /keys/left.txt"])))
    values, shown = _strict_values(), "".join(shown)
    assert json.loads((tmp_path / "solace-keys/recovered.json").read_text(encoding="utf-8")) == {n: values[n] for n in KEY_MATERIAL}
    assert not [n for n, v in values.items() if v in shown] and "SECRET-KEY" not in shown and "PRIVATE KEY" not in shown
    assert (tmp_path / "solace-keys/left.txt").read_text(encoding="utf-8") == ""             # no plaintext file is left


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_custodian_who_left_cannot_open_what_is_written_later(operator, tmp_path):
    """Step 2 of the runbook after a change of the list. The leaver keeps their key and an earlier version of the file, whose entry for
    them holds its data key: put into the new file, it must not open a value that was set after they left."""
    start = _bash_blocks("Create the file of an environment")[0]
    change = _bash_blocks("Escrow")[1]
    (tmp_path / "solace-keys/plain.yaml").write_text("A: synthetic-before\n", encoding="utf-8")
    splice = ("import yaml; old, new = (yaml.safe_load(open(p)) for p in ('/keys/earlier.sops.yaml', 'deploy/secrets/staging.sops.yaml')); "
              "new['sops']['age'] = old['sops']['age']; yaml.safe_dump(new, open('/keys/spliced.sops.yaml', 'w'))")
    res = operator(start, "\n".join([
        "CUSTODIANS='first leaver'", NEW_FILE, "cp deploy/secrets/staging.sops.yaml /keys/earlier.sops.yaml",
        "SOPS_AGE_KEY_FILE=/keys/leaver.agekey sops decrypt /keys/earlier.sops.yaml > /dev/null",
        "age-keygen -o /keys/next.agekey 2>/dev/null",
        "for c in first next; do age-keygen -y /keys/$c.agekey; done > deploy/secrets/escrow-recipients.txt", change,
        """printf '"synthetic-after"' | sops set --value-stdin deploy/secrets/staging.sops.yaml '["A"]'""", f'python -c "{splice}"',
        "for c in first next; do SOPS_AGE_KEY_FILE=/keys/$c.agekey sops decrypt deploy/secrets/staging.sops.yaml | grep -q synthetic-after; done",
        "echo the others can open it",
        "for f in deploy/secrets/staging.sops.yaml /keys/spliced.sops.yaml; do",
        "  if SOPS_AGE_KEY_FILE=/keys/leaver.agekey sops decrypt $f 2>/dev/null; then echo the leaver opens $f; exit 9; fi", "done"]))
    assert res.returncode == 0 and "the others can open it" in res.stdout, res.stdout[-500:] + res.stderr[-2000:]


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_custodian_replaces_a_lost_key_of_the_operator(operator, tmp_path):
    """The way back of the runbook when the operator's key is gone, in the custodian's own shell and with their key only. Twice, because the
    key after it can be lost too, and with a rule for a second environment, which must keep its key."""
    start = _bash_blocks("Create the file of an environment")[0]
    lost = re.search(r"\*\*When the operator's key is lost.*?(?=\n\*\*When)", _section(RUNBOOK, "Escrow"), re.S)[0]
    assert "#re-key-after-a-compromise" in lost
    replace = "\n".join([*re.findall(r"^```bash\n(.*?)^```$", lost, re.M | re.S), *_bash_blocks("Re-key after a compromise")])
    (tmp_path / "solace-keys/plain.yaml").write_text(yaml.safe_dump(_strict_values()), encoding="utf-8")     # synthetic, throwaway
    res = operator(start, "\n".join([
        "CUSTODIANS='escrow second'", NEW_FILE, "age-keygen -o /keys/production.agekey 2>/dev/null",
        "for c in escrow second; do age-keygen -y /keys/$c.agekey; done > deploy/secrets/escrow-recipients.txt",
        "ESCROW=$(paste -sd, deploy/secrets/escrow-recipients.txt)",
        """printf '  - path_regex: production\\\\.sops\\\\.yaml$\\n    age: %s\\n' "$(age-keygen -y /keys/production.agekey),$ESCROW" >> deploy/secrets/.sops.yaml"""]))
    assert res.returncode == 0, res.stderr[-3000:]
    rules, store, keys = tmp_path / "src/deploy/secrets/.sops.yaml", tmp_path / "src/deploy/secrets/staging.sops.yaml", tmp_path / "solace-keys"
    before = yaml.safe_load(rules.read_text(encoding="utf-8"))["creation_rules"]
    assert [r["path_regex"] for r in before] == [r"staging\.sops\.yaml$", r"production\.sops\.yaml$"]
    for name, block in (("staging-2", replace), ("staging-3", replace.replace("staging-2", "staging-3"))):
        for key in {*keys.glob("staging*.agekey")}:
            key.unlink()
        old = yaml.safe_load(rules.read_text(encoding="utf-8"))["creation_rules"][0]["age"].split(",")
        res = operator(start, "\n".join([
            block, "python -m deploy.render_secrets --check --env staging --sops-file deploy/secrets/staging.sops.yaml",
            f"for c in {name} escrow second; do SOPS_AGE_KEY_FILE=/keys/$c.agekey sops decrypt deploy/secrets/staging.sops.yaml > /dev/null; done",
            f"age-keygen -y /keys/{name}.agekey > /keys/new.pub"]))
        assert res.returncode == 0, res.stdout[-1000:] + res.stderr[-3000:]
        assert not [n for n, v in _strict_values().items() if v in res.stdout + res.stderr] and "SECRET-KEY" not in res.stdout + res.stderr
        new = [(keys / "new.pub").read_text(encoding="utf-8").strip(), *old[1:]]
        staging, production = yaml.safe_load(rules.read_text(encoding="utf-8"))["creation_rules"]
        assert new[0] != old[0] and staging["age"].split(",") == new and production == before[1]
        assert {r["recipient"] for r in yaml.safe_load(store.read_text(encoding="utf-8"))["sops"]["age"]} == set(new)


# --- the drill ----------------------------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.e2e
def test_restore_refuses_mismatched_key_material(generated_project, tmp_path):
    target = tmp_path / "t"
    target.mkdir()
    p = generated_project.with_fragments([BACKUP], env={"BACKUP_TARGET_DIR": str(target)})
    p.up(["postgres", "pg-backup"])
    p.execute("CREATE TABLE backup_drill(id int primary key); INSERT INTO backup_drill VALUES (1)")
    backup_id = p.call("pg-backup", "solace-backup", "base-now").strip()
    manifest = json.loads((target / "base" / backup_id / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["key_ids"] == json.loads(p.secret(KEY_IDS_FILE)) and manifest["encryption_key_id"] == "k1"
    p.destroy_volume("postgres", "postgres_data")
    fresh = p.with_regenerated_secrets(keep=["BACKUP_ENCRYPTION_KEY", "POSTGRES_SUPERUSER_PASSWORD"])
    res = fresh.run("pg-restore", profiles=["restore"], check=False)
    assert res.returncode == 3 and "key material does not match backup manifest" in res.stderr, res.stderr
    assert "ENCRYPTION_MASTER_KEY" in res.stdout + res.stderr and "BACKUP_ENCRYPTION_KEY" not in res.stderr
    assert p.secret("ENCRYPTION_MASTER_KEY") not in res.stdout + res.stderr
    # the same keys after a rotation of the master key, as the runbook does it: the backup of before still opens
    kept = [n for n in KEY_MATERIAL if n not in ("ENCRYPTION_MASTER_KEY", *RETIRED)]
    rotated = p.with_regenerated_secrets(keep=[*kept, "POSTGRES_SUPERUSER_PASSWORD"], env={"ENCRYPTION_KEY_ID": "k2"}, values={
        "ENCRYPTION_RETIRED_KEYS_JSON": json.dumps({"k1": p.secret("ENCRYPTION_MASTER_KEY")})})
    assert rotated.run("pg-restore", profiles=["restore"]).returncode == 0
    p.up(["postgres"])
    assert p.psql("SELECT id FROM backup_drill") == [(1,)]
    p.destroy_volume("postgres", "postgres_data")
    assert p.run("pg-restore", profiles=["restore"]).returncode == 0
