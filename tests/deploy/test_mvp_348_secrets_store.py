"""MVP-348 (D-07: SOPS + age): strict secrets come from the environment's SOPS file into one root-only 0400 file per
secret on a tmpfs, owned by the uid that reads it; any decrypt problem fails closed; no value is printed or kept."""
import dataclasses
import functools
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import jwt
import pytest
import yaml

from deploy.env.registry import (
    APP_SERVICES,
    SECRET_READER_UIDS,
    SecretOwnershipError,
    derive_value,
    file_secret_sources,
    generate_value,
    load_registry,
    secret_file_owner,
    secret_values_for_render,
    sources,
)
from deploy.key_ids import KEY_IDS_FILE, key_ids, key_ids_text
from deploy.render_secrets import (
    TLS_FILES,
    DictSource,
    SecretDecryptError,
    SecretMissingError,
    SecretRenderError,
    SopsFileSource,
    _filesystem_type,
    check_encrypted,
    main,
    render,
)
from solace_security.audit_runtime import AuditKeyring
from solace_security.keys import KeyManager, _normalize_pem
from tests.deploy.conftest import REPO, _scrubbed_env

TOOLS = json.loads((REPO / "deploy/sops/tools.json").read_text(encoding="utf-8"))
ENC = "ENC[AES256_GCM,data:AAAA,iv:BBBB,tag:CCCC,type:str]"
ESCROW = "age1" + "e" * 58     # a synthetic recipient, not a real key
DERIVED = {"REDIS_URL", "DATABASE_URL", "SAFETY_REPO_POSTGRES_DSN", "AUTH_PUBLIC_KEYS_JSON", "AUTH_ACTIVE_KID",
           "SERVICE_TOKEN_PUBLIC_KEYS_JSON"}
OPTIONAL = {"ENCRYPTION_RETIRED_KEYS_JSON", "AUDIT_HMAC_RETIRED_KEYS_JSON", "AUTH_RETIRED_PUBLIC_KEYS_JSON", "GOOGLE_OAUTH_CLIENT_SECRET",
            "SMS_AUTH_TOKEN", "ALERTMANAGER_SMTP_PASSWORD"}
RUNBOOK = REPO / "docs/runbooks/secrets.md"
AWS_RUNBOOK = REPO / "infrastructure/aws-staging/DEPLOY.md"
posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")


@functools.cache
def _keys():
    """A signing key for each source that needs one, made once, and the public half of a retired user key."""
    names = [s for s, rows in sources(load_registry(), "strict").items() if rows[0].format == "pem"]
    retired = derive_value("AUTH_PUBLIC_KEYS_JSON", "rsa-user-keyset", {"AUTH_PRIVATE_KEY_PEM": generate_value("pem")})
    return {name: generate_value("pem") for name in names} | {"AUTH_RETIRED_PUBLIC_KEYS_JSON": retired, "ENCRYPTION_RETIRED_KEYS_JSON": json.dumps({"k0": "0a" * 32}),
                                                                 "AUDIT_HMAC_RETIRED_KEYS_JSON": json.dumps(["a" * 40])}


def _store(*, optional=False):
    """A synthetic value for every secret the operator must supply (with ``optional``: for every one they may)."""
    names = [s for s in file_secret_sources(load_registry(), "strict") if optional or s not in OPTIONAL]
    return {name: _keys().get(name) or f"value-{i:03d}-{'x' * 40}" for i, name in enumerate(names)}


def _render(environment, out, values, **kw):
    return render(environment, out, source=DictSource(values), apply_ownership=False, require_tmpfs=False, **kw)


def _content(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def _fake_sops(tmp_path, mapping, *, version=None, fail=False, banner=""):
    """A stand-in for the sops CLI: prints the pinned version, or a fixed JSON mapping, or fails like sops does."""
    (tmp_path / "fake-plain.json").write_text(json.dumps(mapping), encoding="utf-8")
    script = tmp_path / "fake_sops.py"
    script.write_text(textwrap.dedent(f"""
        import json, os, sys
        with open({str(tmp_path / 'calls.jsonl')!r}, "a", encoding="utf-8") as calls:
            calls.write(json.dumps([sys.argv[1:], sorted(os.environ)]) + "\\n")
        if sys.argv[1:] == ["--version"]:
            print("sops {version or TOOLS['sops']['version']}{banner}")
            sys.exit(0)
        sys.stdout.write(open({str(tmp_path / 'fake-plain.json')!r}, encoding="utf-8").read())
        if {fail!r}:   # complete output, but the exit code says that it must not be trusted
            sys.stderr.write("Failed to get the data key required to decrypt the SOPS file.\\n")
            sys.exit(128)
    """), encoding="utf-8")
    key = tmp_path / "age.key"
    key.write_text("throwaway-test-identity", encoding="utf-8")  # a placeholder, never a real age identity
    if os.name == "posix":
        key.chmod(0o400)
    return [sys.executable, str(script)], key


# --- the pinned tools and their image -----------------------------------------------------------------------------


def test_tools_are_pinned_by_version_and_checksum():
    for tool in ("sops", "age"):
        assert re.fullmatch(r"\d+\.\d+\.\d+", TOOLS[tool]["version"]), tool
        assert re.fullmatch(r"[0-9a-f]{64}", TOOLS[tool]["linux_amd64_sha256"]), tool
        assert TOOLS[tool]["url"].startswith("https://github.com/") and f"/v{TOOLS[tool]['version']}/" in TOOLS[tool]["url"], tool
    script = (REPO / "deploy/sops/install_tools.sh").read_text(encoding="utf-8")
    assert "sha256sum -c" in script and "tools.json" in script


def _tool_release(tmp_path):
    """A synthetic release: the two assets and a tools.json that names them, as ``install_tools.sh`` reads it."""
    release = tmp_path / "release"
    (release / "age").mkdir(parents=True)
    for name in ("sops", "age/age", "age/age-keygen"):
        (release / name).write_text(f"#!/bin/sh\necho {name}\n", encoding="utf-8")
    with tarfile.open(release / "age.tar.gz", "w:gz") as tar:
        tar.add(release / "age", arcname="age")
    tools = {tool: {"version": "0.0.1", "url": (release / asset).as_uri(),
                    "linux_amd64_sha256": hashlib.sha256((release / asset).read_bytes()).hexdigest()}
             for tool, asset in (("sops", "sops"), ("age", "age.tar.gz"))}
    return tools, tmp_path / "tools.json", tmp_path / "bin"


def _install(tools, path, target):
    path.write_text(json.dumps(tools), encoding="utf-8")
    target.mkdir(exist_ok=True)
    return subprocess.run(["sh", str(REPO / "deploy/sops/install_tools.sh"), str(path), str(target)],  # noqa: S603, S607
                          capture_output=True, text=True, timeout=120, check=False)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="installs Linux binaries")
def test_the_installer_puts_three_checked_tools_in_place(tmp_path):
    tools, path, target = _tool_release(tmp_path)
    res = _install(tools, path, target)
    assert res.returncode == 0, res.stderr
    assert {p.name: stat.S_IMODE(p.stat().st_mode) for p in target.iterdir()} == dict.fromkeys(("sops", "age", "age-keygen"), 0o755)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="installs Linux binaries")
@pytest.mark.parametrize("tool", ["sops", "age"])
def test_the_installer_installs_nothing_when_one_checksum_differs(tmp_path, tool):
    tools, path, target = _tool_release(tmp_path)
    tools[tool]["linux_amd64_sha256"] = "0" * 64
    res = _install(tools, path, target)
    assert res.returncode == 1 and list(target.iterdir()) == []


def _lock_blocks(path):
    """``{package: its whole requirement, hashes included}`` of a pip lock file."""
    text = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#"))
    return {block.split("==")[0]: block.strip() for block in re.split(r"\n(?=\S)", text) if "==" in block}


def test_the_tools_image_installs_the_runtime_locks_pins():
    ours, lock = _lock_blocks(REPO / "deploy/sops/requirements.txt"), _lock_blocks(REPO / "requirements.lock")
    assert set(ours) == {"pyyaml", "cryptography", "cffi", "pycparser"}
    assert ours == {name: lock[name] for name in ours}
    assert all("--hash=sha256:" in block for block in ours.values())


def test_the_tools_image_holds_no_repository_code_and_no_secret():
    text = (REPO / "deploy/sops/Dockerfile").read_text(encoding="utf-8")
    base = re.search(r"^FROM (\S+)", (REPO / "services/user-service/Dockerfile").read_text(encoding="utf-8"), re.M).group(1)
    go, *rest = re.findall(r"^FROM (\S+)", text, re.M)   # WS-01.F6: the first stage only builds sops and age
    assert rest == [base] and "@sha256:" in base and re.fullmatch(r"golang:\S+@sha256:[0-9a-f]{64}", go)
    copied = [word for line in re.findall(r"^(?:COPY|ADD) (.*)$", text, re.M) for word in line.split()[:-1]]
    assert sorted(copied) == ["--from=tools", "/out/", "deploy/sops/go.mod", "deploy/sops/go.sum", "deploy/sops/requirements.txt"]
    assert "--require-hashes" in text


# --- owners -------------------------------------------------------------------------------------------------------


def test_each_file_is_owned_by_the_uid_that_reads_it(registry):
    assert secret_file_owner(registry, "AUTH_SECRET_KEY") == 1000
    assert secret_file_owner(registry, "GRAFANA_ADMIN_PASSWORD") == 472
    assert secret_file_owner(registry, "ALERTMANAGER_SMTP_PASSWORD") == 65534
    assert secret_file_owner(registry, "BASIC_AUTH_HASH") == 0
    assert secret_file_owner(registry, "POSTGRES_SUPERUSER_PASSWORD") == 0
    # shared with a root process that may read any file: the server keeps DAC_OVERRIDE, the app does not have it
    for shared in ("REDIS_PASSWORD", "POSTGRES_PASSWORD", "WEAVIATE_API_KEY"):
        assert secret_file_owner(registry, shared) == 1000, shared
    for source in [*file_secret_sources(registry), *DERIVED]:
        secret_file_owner(registry, source)  # every source has readers that can share one 0400 file


def test_reader_uids_name_every_container_that_does_not_run_as_root():
    assert SECRET_READER_UIDS == dict.fromkeys((*APP_SERVICES, "migrate"), 1000) | {"grafana": 472, "alertmanager": 65534}


@pytest.mark.parametrize("other", ["grafana", "caddy"])
def test_a_source_two_uids_cannot_share_is_refused(registry, other):
    # grafana: another uid; caddy: root, but not on the list of the containers that keep DAC_OVERRIDE
    row = next(v for v in registry if v.source == "AUTH_SECRET_KEY")
    with pytest.raises(SecretOwnershipError) as exc:
        secret_file_owner([row, dataclasses.replace(row, services=(other,))], "AUTH_SECRET_KEY")
    assert exc.value.names == ["AUTH_SECRET_KEY"]


def test_a_source_nobody_reads_has_no_owner(registry):
    with pytest.raises(SecretOwnershipError) as exc:
        secret_file_owner(registry, "NOT_A_SOURCE")
    assert exc.value.names == ["NOT_A_SOURCE"]


# --- render -------------------------------------------------------------------------------------------------------


def test_render_writes_one_0400_file_per_secret(tmp_path):
    values = _store(optional=True)
    report = _render("production", tmp_path / "secrets", values)
    files = {p.name for p in (tmp_path / "secrets").iterdir()}
    assert files == set(values) | set(report.derived) | {KEY_IDS_FILE} and set(report.derived) == DERIVED
    assert all(v not in repr(report) for v in values.values())
    assert (tmp_path / "secrets" / "AUTH_SECRET_KEY").read_text(encoding="utf-8") == values["AUTH_SECRET_KEY"]
    assert set(report.owners) == set(report.names) | set(report.derived)
    if os.name == "posix":
        assert {stat.S_IMODE((tmp_path / "secrets" / n).stat().st_mode) for n in files} == {0o400}
        assert stat.S_IMODE((tmp_path / "secrets").stat().st_mode) == 0o700


def test_the_urls_with_a_password_are_built_and_never_asked_for(tmp_path):
    values = _store()
    _render("staging", tmp_path / "s", values)
    assert (tmp_path / "s/REDIS_URL").read_text(encoding="utf-8") == f"redis://:{values['REDIS_PASSWORD']}@redis:6379/0"
    assert values["POSTGRES_MIGRATOR_PASSWORD"] in (tmp_path / "s/DATABASE_URL").read_text(encoding="utf-8")


def test_an_optional_secret_that_is_absent_becomes_an_empty_file(tmp_path):
    # compose cannot mount a file that does not exist; SOPS cannot encrypt an empty string, so it is absent there
    report = _render("staging", tmp_path / "s", _store())
    assert {p.name for p in (tmp_path / "s").iterdir() if p.stat().st_size == 0} == OPTIONAL == set(report.empty)


def test_render_mounts_everything_the_strict_stack_needs(tmp_path, render):
    # the compose file and the renderer read the same registry; the TLS files come from gen_certs
    config = render("strict", fragments=("docker-compose.observability.yml", "docker-compose.backup.yml"), overrides={
        "ALERTMANAGER_EMAIL_TO": "ops@solace.example.invalid", "ALERTMANAGER_SMTP_SMARTHOST": "relay.invalid:587"}).config
    mounted = {Path(d["file"]).name for kind in ("configs", "secrets") for name, d in config[kind].items()
               if "file" in d and not name.startswith("strict-")}   # those are checks of the repository, no secrets
    _render("production", tmp_path / "s", _store())
    assert mounted == {p.name for p in (tmp_path / "s").iterdir()} | set(TLS_FILES)


@pytest.mark.parametrize("blank", [None, "", "  \n"])
def test_render_is_all_or_nothing(tmp_path, blank):
    values = _store() | {"ENCRYPTION_MASTER_KEY": blank}
    with pytest.raises(SecretMissingError) as exc:
        _render("production", tmp_path / "secrets", {k: v for k, v in values.items() if v is not None})
    assert exc.value.names == ["ENCRYPTION_MASTER_KEY"] and list(tmp_path.iterdir()) == []


def test_render_names_every_missing_secret_at_once(tmp_path):
    with pytest.raises(SecretMissingError) as exc:
        _render("production", tmp_path / "secrets", {})
    assert exc.value.names == list(_store()) and "AUTH_SECRET_KEY" in str(exc.value)


def test_a_password_that_would_break_its_url_is_refused(tmp_path):
    # redis://:pa/ss@redis would name another host: the services would start with a wrong address, not with an error
    values = _store() | {"REDIS_PASSWORD": "synthetic/with@signs"}
    with pytest.raises(SecretRenderError, match="REDIS_PASSWORD") as exc:
        _render("production", tmp_path / "secrets", values)
    assert "synthetic" not in str(exc.value) and list(tmp_path.iterdir()) == []


def test_a_failed_rerender_keeps_the_previous_files(tmp_path):
    values = _store()
    _render("production", tmp_path / "secrets", values)
    broken = {k: v for k, v in values.items() if k != "AUTH_SECRET_KEY"}
    with pytest.raises(SecretMissingError):
        _render("production", tmp_path / "secrets", broken)
    assert (tmp_path / "secrets" / "AUTH_SECRET_KEY").read_text(encoding="utf-8") == values["AUTH_SECRET_KEY"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["secrets"]


@pytest.mark.parametrize("nth_replace", [1, 2])
def test_an_io_error_in_a_rerender_keeps_the_previous_files(tmp_path, monkeypatch, nth_replace):
    # 1: the old directory cannot be moved aside; 2: it is aside and the new one cannot take its place
    _render("production", tmp_path / "secrets", _store())
    before, calls, real = _content(tmp_path / "secrets"), [], os.rename

    def failing(src, dst):
        calls.append(src)
        if len(calls) == nth_replace:
            raise OSError(5, "synthetic")
        real(src, dst)

    monkeypatch.setattr("deploy.render_secrets.os.rename", failing)
    with pytest.raises(SecretRenderError):
        _render("production", tmp_path / "secrets", _store() | {"AUTH_SECRET_KEY": "n" * 48})
    assert _content(tmp_path / "secrets") == before
    assert [p.name for p in tmp_path.iterdir()] == ["secrets"]


def test_a_write_error_leaves_nothing_behind(tmp_path, monkeypatch):
    real = os.open

    def full_disk(path, *args, **kw):
        if Path(path).name == "POSTGRES_PASSWORD":   # some files are written before it
            raise OSError(28, "synthetic")
        return real(path, *args, **kw)

    monkeypatch.setattr("deploy.render_secrets.os.open", full_disk)
    with pytest.raises(SecretRenderError):
        _render("production", tmp_path / "secrets", _store())
    assert list(tmp_path.iterdir()) == []


def test_a_rerender_replaces_changed_and_dropped_secrets(tmp_path):
    values = _store(optional=True)
    _render("production", tmp_path / "secrets", values)
    changed = {k: v for k, v in values.items() if k != "SMS_AUTH_TOKEN"} | {"AUTH_SECRET_KEY": "n" * 48}
    _render("production", tmp_path / "secrets", changed)
    after = _content(tmp_path / "secrets")
    assert after["AUTH_SECRET_KEY"] == b"n" * 48 and after["SMS_AUTH_TOKEN"] == b""


def test_a_rerender_carries_the_postgres_tls_files_over(tmp_path):
    # they are generated on the host and exist nowhere else: without them the strict database does not start
    out = tmp_path / "secrets"
    report = _render("production", out, _store())
    assert report.kept == []
    for name in TLS_FILES:
        (out / name).write_text(f"synthetic {name}\n", encoding="utf-8")
        (out / name).chmod(0o600 if name == "server.key" else 0o644)
    (out / "stray").write_text("not ours", encoding="utf-8")
    report = _render("production", out, _store())
    after = _content(out)
    assert {n: after[n].decode() for n in TLS_FILES} == {n: f"synthetic {n}\n" for n in TLS_FILES}
    assert set(report.kept) == set(TLS_FILES) and "stray" not in after
    if os.name == "posix":
        assert {n: stat.S_IMODE((out / n).stat().st_mode) for n in TLS_FILES} == {
            "postgres-ca.crt": 0o644, "server.crt": 0o644, "server.key": 0o400}


def test_a_later_render_removes_what_a_killed_one_left(tmp_path):
    # the leftovers hold plaintext secrets
    for name in ("secrets.tmp-0123abcd", "secrets.old-0123abcd"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "AUTH_SECRET_KEY").write_text("synthetic", encoding="utf-8")
    (tmp_path / "secrets-other").mkdir()
    _render("production", tmp_path / "secrets", _store())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["secrets", "secrets-other"]


@pytest.mark.parametrize("environment", ["development", "test", "prod", "Production", ""])
def test_render_refuses_non_strict_environments(tmp_path, environment):
    with pytest.raises(ValueError):
        _render(environment, tmp_path / "s", _store())
    assert list(tmp_path.iterdir()) == []


def test_render_refuses_a_target_that_is_not_tmpfs(tmp_path, monkeypatch):
    monkeypatch.setattr("deploy.render_secrets._filesystem_type", lambda path: "ext4")
    with pytest.raises(SecretRenderError, match="tmpfs"):
        render("production", tmp_path / "s", source=DictSource(_store()), apply_ownership=False, require_tmpfs=True)
    assert not (tmp_path / "s").exists()


@posix_only
@pytest.mark.parametrize("kind", ["link", "file", "no parent"])
def test_render_refuses_a_target_it_cannot_replace_as_a_whole(tmp_path, kind):
    out = tmp_path / "s"
    if kind == "link":
        (tmp_path / "elsewhere").mkdir()
        out.symlink_to(tmp_path / "elsewhere")
    elif kind == "file":
        out.write_text("x", encoding="utf-8")
    else:
        out = tmp_path / "absent" / "s"
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(SecretRenderError):
        _render("production", out, _store())
    assert sorted(p.name for p in tmp_path.iterdir()) == before


MOUNTS = """\
22 1 259:1 / / rw,relatime shared:1 - ext4 /dev/root rw
30 22 0:26 / /run rw,nosuid shared:5 - tmpfs tmpfs rw
31 30 0:27 / /run/secrets rw,nosuid - tmpfs tmpfs rw,size=16384k
32 30 259:1 /x /run/on\\040disk rw - ext4 /dev/root rw
33 31 259:1 /y /run/secrets/covered rw - ext4 /dev/root rw
34 33 0:28 / /run/secrets/covered rw - tmpfs tmpfs rw
"""


@posix_only
@pytest.mark.parametrize(("path", "expected"), [
    ("/run/secrets/staging", "tmpfs"), ("/run/secretsother", "tmpfs"), ("/runner", "ext4"), ("/etc", "ext4"),
    ("/run/on disk/x", "ext4"), ("/run/secrets/covered", "tmpfs")])
def test_the_file_system_comes_from_the_longest_mount_point(tmp_path, monkeypatch, path, expected):
    (tmp_path / "mountinfo").write_text(MOUNTS, encoding="utf-8")
    monkeypatch.setattr("deploy.render_secrets.MOUNTINFO", tmp_path / "mountinfo")
    assert _filesystem_type(Path(path)) == expected


def test_an_unknown_file_system_is_not_a_tmpfs(tmp_path, monkeypatch):
    monkeypatch.setattr("deploy.render_secrets.MOUNTINFO", tmp_path / "absent")
    assert _filesystem_type(tmp_path) != "tmpfs"


def test_as_root_on_linux_both_checks_are_on(tmp_path, monkeypatch):
    monkeypatch.setattr("deploy.render_secrets._running_as_root_on_linux", lambda: True)
    monkeypatch.setattr("deploy.render_secrets._filesystem_type", lambda path: "tmpfs")
    given = {}
    monkeypatch.setattr("deploy.render_secrets.os.chown", lambda path, uid, gid: given.update({Path(path).name: (uid, gid)}),
                        raising=False)
    report = render("production", tmp_path / "s", source=DictSource(_store()))
    assert {n: uid for n, (uid, _) in given.items() if n in report.owners} == report.owners
    monkeypatch.setattr("deploy.render_secrets._filesystem_type", lambda path: "ext4")
    with pytest.raises(SecretRenderError, match="tmpfs"):
        render("production", tmp_path / "s2", source=DictSource(_store()))


# --- the SOPS source ----------------------------------------------------------------------------------------------


def test_sops_source_decrypts_with_the_pinned_binary(tmp_path):
    values = _store()
    cmd, key = _fake_sops(tmp_path, values | {"sops": {"mac": "x"}}, banner=" (latest)\\nsecond line")
    path = tmp_path / "staging.sops.yaml"
    src = SopsFileSource(path, sops_cmd=cmd, age_key_file=key)
    assert src.get("AUTH_SECRET_KEY") == values["AUTH_SECRET_KEY"]
    assert src.get("NOT_A_SECRET") is None and src.get("sops") is None
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [args for args, _ in calls] == [["--version"], ["--decrypt", "--output-type", "json", str(path)]]  # once
    # nothing else of the operator's shell reaches sops (LC_CTYPE is set by the fake's own interpreter)
    assert all(set(names) - {"LC_CTYPE"} == {"PATH", "SOPS_AGE_KEY_FILE"} for _, names in calls)


def test_sops_source_reads_the_key_path_from_the_environment(tmp_path, monkeypatch):
    values = _store()
    cmd, key = _fake_sops(tmp_path, values)
    monkeypatch.setenv("SOPS_AGE_KEY_FILE", str(key))
    assert SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd).get("AUTH_SECRET_KEY") == values["AUTH_SECRET_KEY"]


def test_sops_source_fails_closed_without_echoing_sops(tmp_path):
    cmd, key = _fake_sops(tmp_path, _store(), fail=True)
    with pytest.raises(SecretDecryptError) as exc:
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd, age_key_file=key).get("AUTH_SECRET_KEY")
    assert "data key" not in str(exc.value) and "staging.sops.yaml" in str(exc.value)


@pytest.mark.parametrize("plain", [["a-list-of-synthetic"], {"AUTH_SECRET_KEY": {"nested": "synthetic"}}, {"AUTH_SECRET_KEY": 1234567}])
def test_sops_source_accepts_only_a_flat_mapping_of_strings(tmp_path, plain):
    cmd, key = _fake_sops(tmp_path, plain)
    with pytest.raises(SecretDecryptError) as exc:
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd, age_key_file=key).get("AUTH_SECRET_KEY")
    assert "synthetic" not in str(exc.value) and "1234567" not in str(exc.value)


def test_sops_source_refuses_output_that_is_no_json_without_showing_it(tmp_path):
    cmd, key = _fake_sops(tmp_path, {})
    (tmp_path / "fake-plain.json").write_text("AUTH_SECRET_KEY: synthetic-plain", encoding="utf-8")
    with pytest.raises(SecretDecryptError) as exc:
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd, age_key_file=key).get("AUTH_SECRET_KEY")
    assert "synthetic" not in str(exc.value) and exc.value.__cause__ is None and exc.value.__suppress_context__


@pytest.mark.parametrize("version", ["0.0.1", TOOLS["sops"]["version"] + "1"])
def test_sops_source_refuses_an_unpinned_sops(tmp_path, version):
    cmd, key = _fake_sops(tmp_path, _store(), version=version)
    with pytest.raises(SecretDecryptError, match="version"):
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd, age_key_file=key).get("AUTH_SECRET_KEY")


def test_sops_source_reports_a_missing_sops(tmp_path):
    _, key = _fake_sops(tmp_path, _store())
    with pytest.raises(SecretDecryptError, match="version"):
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=[str(tmp_path / "absent")], age_key_file=key).get("X")


def test_sops_source_requires_the_age_key_file(tmp_path, monkeypatch):
    cmd, _ = _fake_sops(tmp_path, _store())
    monkeypatch.delenv("SOPS_AGE_KEY_FILE", raising=False)
    with pytest.raises(SecretDecryptError, match="SOPS_AGE_KEY_FILE"):
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd).get("AUTH_SECRET_KEY")
    with pytest.raises(SecretDecryptError, match="SOPS_AGE_KEY_FILE"):
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd, age_key_file=tmp_path / "absent").get("AUTH_SECRET_KEY")


@posix_only
@pytest.mark.parametrize("mode", [0o644, 0o440, 0o402])
def test_sops_source_refuses_a_readable_age_key(tmp_path, mode):
    cmd, key = _fake_sops(tmp_path, _store())
    key.chmod(mode)
    with pytest.raises(SecretDecryptError, match="permissions"):
        SopsFileSource(tmp_path / "staging.sops.yaml", sops_cmd=cmd, age_key_file=key).get("AUTH_SECRET_KEY")


# --- the check without a key --------------------------------------------------------------------------------------


def _encrypted_doc(registry):
    doc = {s: ENC for s in file_secret_sources(registry, "strict") if s not in OPTIONAL}
    doc["sops"] = {"age": [{"recipient": "age1" + "q" * 58, "enc": "synthetic"}, {"recipient": ESCROW, "enc": "synthetic"}],
                   "unencrypted_suffix": "_unencrypted"}
    return doc


def _check(tmp_path, doc, registry):
    path = tmp_path / "staging.sops.yaml"
    path.write_text(doc if isinstance(doc, str) else yaml.safe_dump(doc), encoding="utf-8")
    return check_encrypted(path, registry, escrow_recipients=[ESCROW])


def test_check_finds_plaintext_and_missing_entries_without_decrypting(tmp_path, registry):
    doc = _encrypted_doc(registry)
    assert _check(tmp_path, doc, registry) == []
    assert _check(tmp_path, doc | {"SMS_AUTH_TOKEN": ENC}, registry) == []
    doc["AUTH_SECRET_KEY"] = "plain-value-oops"
    doc.pop("ENCRYPTION_MASTER_KEY")
    problems = _check(tmp_path, doc, registry)
    assert any("AUTH_SECRET_KEY" in p and "not encrypted" in p for p in problems)
    assert any("ENCRYPTION_MASTER_KEY" in p and "missing" in p for p in problems)
    assert len(problems) == 2 and all("plain-value-oops" not in p for p in problems)


@pytest.mark.parametrize(("change", "name", "says"), [
    ({"SMS_AUTH_TOKEN": ""}, "SMS_AUTH_TOKEN", "remove it"),                  # SOPS leaves an empty string in plaintext
    ({"AUTH_SECRET_KEY": ""}, "AUTH_SECRET_KEY", "missing"),
    ({"AUTH_SECRET_KEY": ENC.replace("type:str", "type:int")}, "AUTH_SECRET_KEY", "quote"),   # 123456 without quotes
    ({"AUTH_SECRET_KEY": ENC + " plain-tail"}, "AUTH_SECRET_KEY", "not encrypted"),
    ({"AUTH_SECRET_KEY": {"nested": ENC}}, "AUTH_SECRET_KEY", "not encrypted"),
    ({"REDIS_URL": ENC}, "REDIS_URL", "built"),                               # nobody supplies a derived one
    ({"SMS_AUTH_TOKN": ENC}, "SMS_AUTH_TOKN", "no secret"),                   # a typing error would switch SMS off
    ({"LLM_PORTKEY_API_KEY": ENC}, "LLM_PORTKEY_API_KEY", "no secret"),       # development only
    ({"NOTE_unencrypted": "plain-value-oops"}, "NOTE_unencrypted", "not encrypted"),
    ({"sops": {}}, "sops", "age"), ({"sops": {"age": []}}, "sops", "age"),
    ({"sops": {"age": [{"recipient": "", "enc": "x"}]}}, "sops", "age"),
])
def test_check_names_each_problem(tmp_path, registry, change, name, says):
    problems = _check(tmp_path, _encrypted_doc(registry) | change, registry)
    assert problems and all(name in p for p in problems) and any(says in p for p in problems), problems
    assert all("plain" not in p for p in problems)


def test_check_reports_a_repeated_name(tmp_path, registry):
    # the last one wins when the file is read, so an earlier plaintext value would stay unseen
    text = "AUTH_SECRET_KEY: plain-value-oops\n" + yaml.safe_dump(_encrypted_doc(registry))
    problems = _check(tmp_path, text, registry)
    assert any("AUTH_SECRET_KEY" in p and "twice" in p for p in problems) and "plain-value" not in "".join(problems)


@pytest.mark.parametrize("text", ["", "- a\n", "a: [plain-value-oops\n", "\x00"])
def test_check_reports_a_file_that_is_no_mapping(tmp_path, registry, text):
    problems = _check(tmp_path, text, registry)
    assert problems and "plain-value" not in "".join(problems)


def test_check_reports_a_file_that_does_not_exist(tmp_path, registry):
    assert check_encrypted(tmp_path / "staging.sops.yaml", registry, escrow_recipients=[ESCROW])


# --- the command --------------------------------------------------------------------------------------------------


@pytest.fixture
def cli_source(monkeypatch):
    values = _store()
    monkeypatch.setattr("deploy.render_secrets._build_source", lambda args: DictSource(values))
    monkeypatch.setattr("deploy.render_secrets._running_as_root_on_linux", lambda: False)
    return values


def test_cli_prints_names_only(tmp_path, cli_source, capsys):
    assert main(["--env", "production", "--sops-file", str(tmp_path / "production.sops.yaml"),
                 "--out", str(tmp_path / "s")]) == 0
    out = capsys.readouterr()
    assert "AUTH_SECRET_KEY" in out.out and all(v not in out.out + out.err for v in cli_source.values())
    assert "SMS_AUTH_TOKEN" in out.out.split("empty")[1]


def test_cli_fails_with_the_names_of_missing_secrets(tmp_path, cli_source, capsys):
    del cli_source["AUDIT_HMAC_KEY"]
    assert main(["--env", "production", "--sops-file", str(tmp_path / "production.sops.yaml"), "--out", str(tmp_path / "s")]) == 1
    out = capsys.readouterr()
    assert "AUDIT_HMAC_KEY" in out.err and all(v not in out.out + out.err for v in cli_source.values())


@pytest.mark.parametrize("name", ["staging.sops.yaml", "other.yaml", "history/staging/20261224T000000Z.sops.yaml"])
def test_cli_refuses_the_file_of_another_environment(tmp_path, cli_source, capsys, name):
    # production on the secrets of staging: two environments would share their keys
    for mode in (["--out", str(tmp_path / "s")], ["--check"]):
        assert main(["--env", "production", "--sops-file", str(tmp_path / name), *mode]) == 1
        assert "production" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


def test_cli_renders_an_earlier_version_of_the_same_environment(tmp_path, cli_source):
    path = tmp_path / "history/production/20261224T000000Z.sops.yaml"
    assert main(["--env", "production", "--sops-file", str(path), "--out", str(tmp_path / "s")]) == 0


def test_cli_check_needs_no_key(tmp_path, registry, capsys, monkeypatch):
    monkeypatch.delenv("SOPS_AGE_KEY_FILE", raising=False)
    path = tmp_path / "staging.sops.yaml"
    (tmp_path / "escrow-recipients.txt").write_text(ESCROW + "\n", encoding="utf-8")
    (tmp_path / ".sops.yaml").write_text("creation_rules:\n  - path_regex: staging\\.sops\\.yaml$\n    age: age1" + "q" * 58 + f",{ESCROW}\n", encoding="utf-8")
    args = ["--check", "--env", "staging", "--sops-file", str(path)]
    path.write_text(yaml.safe_dump(_encrypted_doc(registry)), encoding="utf-8")
    assert main(args) == 0
    path.write_text(yaml.safe_dump(_encrypted_doc(registry) | {"AUTH_SECRET_KEY": "plain-value-oops"}), encoding="utf-8")
    assert main(args) == 1
    out = capsys.readouterr()
    assert "AUTH_SECRET_KEY" in out.err and "plain-value-oops" not in out.out + out.err


@pytest.mark.parametrize("args", [["--env", "production"], ["--env", "development", "--check"], ["--env", "staging", "--check", "--out", "x"]])
def test_cli_usage_errors(args, capsys):
    assert main([*args, "--sops-file", "deploy/secrets/production.sops.yaml"]) == 2


# --- the tree and the settings file -------------------------------------------------------------------------------


def test_no_age_private_key_or_secret_store_call_in_the_tree():
    for root in ("deploy", "infrastructure", "docs/runbooks"):
        for p in (REPO / root).rglob("*"):
            if p.is_file() and p.suffix in {".py", ".sh", ".md", ".yaml", ".yml", ".json", ".txt", ""}:
                text = p.read_text(encoding="utf-8", errors="ignore")
                assert "AGE-SECRET-KEY-" not in text, p
                assert "get-secret-value" not in text and "secretsmanager" not in text.lower(), p


@pytest.mark.parametrize("line", ["BEDROCK_MODEL_ID=REPLACE_AT_DEPLOY_FROM_LIST_FOUNDATION_MODELS", "DOMAIN='REPLACE_AT_DEPLOY'",
                                  "export BEDROCK_MODEL_ID=\"REPLACE_AT_DEPLOY_X\"  # choose it"])
def test_the_settings_scan_refuses_a_placeholder(tmp_path, capsys, line):
    from deploy.env.scan_env_file import main as scan
    path = tmp_path / "staging.env"
    path.write_text(f"ENVIRONMENT=staging\n{line}\n", encoding="utf-8")
    assert scan([str(path)]) == 1
    out = capsys.readouterr().out
    assert re.search(r"(BEDROCK_MODEL_ID|DOMAIN): still holds the placeholder", out) and "no secret holds a value" not in out
    assert scan([str(path), "--blank"]) == 1 and line in path.read_text(encoding="utf-8")   # a setting is never emptied


def test_the_settings_scan_accepts_a_chosen_value_and_a_comment(tmp_path, capsys):
    from deploy.env.scan_env_file import main as scan
    path = tmp_path / "staging.env"
    path.write_text("BEDROCK_MODEL_ID=vendor.model-1\n# DOMAIN=REPLACE_AT_DEPLOY\nDOMAIN=x.example  # was REPLACE_AT_DEPLOY\n", encoding="utf-8")
    assert scan([str(path)]) == 0 and "no secret holds a value" in capsys.readouterr().out


def test_the_model_placeholder_of_the_registry_is_one_the_scan_knows(tmp_path):
    from deploy.env.scan_env_file import main as scan
    example = next(v.example for v in load_registry() if v.name == "BEDROCK_MODEL_ID")
    (tmp_path / "e").write_text(f"BEDROCK_MODEL_ID={example}\n", encoding="utf-8")
    assert scan([str(tmp_path / "e")]) == 1


# --- real sops and age --------------------------------------------------------------------------------------------


def _blocks(path, heading):
    """The bash blocks of one section of a runbook, in order."""
    text = path.read_text(encoding="utf-8")
    section = re.split(r"\n#{2,4} ", text.split(f" {heading}\n", 1)[1], maxsplit=1)[0]
    found = re.findall(r"^```bash\n(.*?)^```$", section, re.M | re.S)
    assert found, heading
    return found


@pytest.mark.integration
@pytest.mark.realinfra
def test_real_sops_and_age_round_trip_in_the_pinned_container(sops_tools, tmp_path, registry):
    given = secret_values_for_render(registry, "strict")
    values = {s: given[s] for s in file_secret_sources(registry, "strict") if given[s]}
    (tmp_path / "plain.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")  # synthetic, throwaway
    script = textwrap.dedent(f"""
        set -eu
        trap 'rm -f /work/key.txt /work/other.txt /work/escrow-key.txt /work/plain.yaml; chmod -R a+rwX /work' EXIT
        sops --version | grep -q "{TOOLS['sops']['version']}"
        age --version | grep -q "{TOOLS['age']['version']}"
        age-keygen -o /work/key.txt 2>/dev/null && chmod 0400 /work/key.txt
        age-keygen -o /work/escrow-key.txt 2>/dev/null
        age-keygen -y /work/escrow-key.txt > /work/escrow.txt
        printf 'creation_rules:\\n  - age: %s,%s\\n' "$(age-keygen -y /work/key.txt)" "$(cat /work/escrow.txt)" > /work/.sops.yaml
        CHECK="python -m deploy.render_secrets --check --env staging --sops-file /work/staging.sops.yaml --escrow-recipients /work/escrow.txt"
        sops --encrypt --age "$(age-keygen -y /work/key.txt)" --input-type yaml --output-type yaml \\
            /work/plain.yaml > /work/staging.sops.yaml
        if $CHECK; then exit 8; fi
        sops --encrypt --age "$(age-keygen -y /work/key.txt),$(cat /work/escrow.txt)" --input-type yaml --output-type yaml \\
            /work/plain.yaml > /work/staging.sops.yaml
        rm /work/plain.yaml
        $CHECK
        SOPS_AGE_KEY_FILE=/work/key.txt python -m deploy.render_secrets --env staging \\
            --sops-file /work/staging.sops.yaml --out /run/secrets/staging
        stat -c '%n %a %u' /run/secrets/staging/* > /work/stat.txt
        stat -c '%a' /run/secrets/staging > /work/dirmode.txt
        (cd /run/secrets/staging && sha256sum *) > /work/sums.txt
        age-keygen -o /work/other.txt 2>/dev/null && chmod 0400 /work/other.txt
        if SOPS_AGE_KEY_FILE=/work/other.txt python -m deploy.render_secrets --env staging \\
            --sops-file /work/staging.sops.yaml --out /run/secrets/staging; then exit 9; fi
        if SOPS_AGE_KEY_FILE=/work/key.txt python -m deploy.render_secrets --env staging \\
            --sops-file /work/staging.sops.yaml --out /work/on-disk; then exit 10; fi
        test ! -e /work/on-disk
        stat -c '%n %a %u' /run/secrets/staging/* > /work/stat-after.txt
        ls -A /run/secrets > /work/left.txt
    """)
    res = sops_tools(script, work=tmp_path)
    assert res.returncode == 0, res.stderr[-2000:]
    assert all(v not in res.stdout + res.stderr for v in values.values())
    rows = [line.split() for line in (tmp_path / "stat.txt").read_text(encoding="utf-8").splitlines()]
    ids = {KEY_IDS_FILE: key_ids_text(key_ids(given))}
    assert {Path(n).name for n, _, _ in rows} == set(given) | set(ids)
    assert {mode for _, mode, _ in rows} == {"400"}
    assert all(int(uid) == (0 if Path(n).name in ids else secret_file_owner(registry, Path(n).name)) for n, _, uid in rows)
    sums = {n: s for s, n in (line.split() for line in (tmp_path / "sums.txt").read_text(encoding="utf-8").splitlines())}
    assert sums == {n: hashlib.sha256(v.encode()).hexdigest() for n, v in (given | ids).items()}
    assert (tmp_path / "dirmode.txt").read_text(encoding="utf-8").strip() == "700"
    assert (tmp_path / "stat-after.txt").read_text(encoding="utf-8") == (tmp_path / "stat.txt").read_text(encoding="utf-8")
    assert (tmp_path / "left.txt").read_text(encoding="utf-8").split() == ["staging"]
    encrypted = (tmp_path / "staging.sops.yaml").read_bytes()
    assert b"AUTH_SECRET_KEY" in encrypted and values["AUTH_SECRET_KEY"].encode() not in encrypted


def _throwaway_recipient(sops_tools, tmp_path):
    """The public half of an escrow key that nobody keeps."""
    return sops_tools("age-keygen 2>/dev/null | age-keygen -y", work=tmp_path).stdout.strip()


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_commands_of_the_runbook_create_rotate_and_rekey_a_file(sops_tools, tmp_path, registry):
    """The operator's blocks as they stand in docs/runbooks/secrets.md, in the tools image, on a throwaway key."""
    create, rotate, rekey = (_blocks(RUNBOOK, h) for h in ("Create the file of an environment", "Rotate a secret", "Re-key after a compromise"))
    (tmp_path / "secrets").mkdir()
    (tmp_path / "keys").mkdir()
    (tmp_path / "secrets/escrow-recipients.txt").write_text(f"# synthetic\n{_throwaway_recipient(sops_tools, tmp_path)}\n", encoding="utf-8")
    typed = {"EMAIL_SMTP_USERNAME": "synthetic-user", "EMAIL_SMTP_PASSWORD": "synthetic-password-1", "BASIC_AUTH_HASH": "$2a$14$" + "x" * 53}
    inner = [b.replace("deploy/secrets/", "/work/secrets/") for b in (*create[1:], *rotate, *rekey)]   # create[0] starts the container
    make_key, new_file, supplied, check = inner[:len(create) - 1]
    typing = "\n".join(re.sub(r"^(type_secret (\w+))$", lambda m: f"printf '%s\\n' '{typed[m[2]]}' | {m[1]}", line)
                       for line in supplied.splitlines())
    assert all(f"| type_secret {name}" in typing for name in typed)
    decrypt = "sops --decrypt --output-type json /work/secrets/staging.sops.yaml"
    keep, one_value, signing_key, compromise, master = inner[len(create) - 1:len(create) - 1 + len(rotate)]
    new_key, switch, *after = inner[len(create) - 1 + len(rotate):]
    script = "\n".join([
        "set -eu", "trap 'chmod -R a+rwX /work' EXIT", "ln -s /work/keys /keys",
        make_key, new_file, typing, check, f"{decrypt} > /work/first.json",
        keep, one_value, signing_key, master, f"{decrypt} > /work/second.json",
        compromise, f"{decrypt} > /work/compromise.json", compromise,   # the second time without a retired key in the file
        "if new_signing_key AUTH_SECRET_KEY; then exit 10; fi",         # a wrong name changes nothing
        f"{decrypt} > /work/last.json",
        new_key, switch, *after, f"{decrypt} > /work/third.json",
        f"if SOPS_AGE_KEY_FILE=/keys/staging.agekey {decrypt} >/dev/null 2>&1; then exit 9; fi",
        "python -m deploy.render_secrets --check --env staging --sops-file /work/secrets/staging.sops.yaml",
        "python -m deploy.render_secrets --env staging --sops-file /work/secrets/staging.sops.yaml --out /run/secrets/staging",
    ])
    res = sops_tools(script, work=tmp_path)
    assert res.returncode == 0, res.stderr[-3000:]
    first, second, compromised, last, third = (json.loads((tmp_path / f"{n}.json").read_text(encoding="utf-8"))
                                               for n in ("first", "second", "compromise", "last", "third"))
    assert set(first) == set(_store()) and {n: first[n] for n in typed} == typed
    formats = {s: rows[0].format for s, rows in sources(registry, "strict").items()}
    assert re.fullmatch(r"[0-9a-f]{64}", first["ENCRYPTION_MASTER_KEY"]) and formats["ENCRYPTION_MASTER_KEY"] == "hex64"
    changed = {n for n in first if first[n] != second[n]}
    signers = {"AUTH_PRIVATE_KEY_PEM", "SERVICE_TOKEN_PRIVATE_KEY_PEM.safety-service"}
    assert {"ENCRYPTION_MASTER_KEY"} | signers <= changed and len(changed) == 4      # and the one value of new_value
    assert json.loads(second["ENCRYPTION_RETIRED_KEYS_JSON"]) == {"k1": first["ENCRYPTION_MASTER_KEY"]}
    assert third == last
    pem = second["AUTH_PRIVATE_KEY_PEM"]                 # one line, as the format of the registry wants it
    assert "\n" not in pem and _normalize_pem(pem).startswith("-----BEGIN PRIVATE KEY-----\n")
    # what the render makes of the file after the planned rotation: a token of the old key still verifies, the new key signs
    old, new = ({n: derive_value(n, kind, doc) for n, kind in (("kid", "rsa-user-kid"), ("keys", "rsa-user-keyset"))} for doc in (first, second))
    keyset = json.loads(new["keys"])
    assert set(keyset) == {old["kid"], new["kid"]} and set(json.loads(second["AUTH_RETIRED_PUBLIC_KEYS_JSON"])) == {old["kid"]}
    for kid, doc in ((old["kid"], first), (new["kid"], second)):
        signer = KeyManager(active_kid=kid, private_pem=_normalize_pem(doc["AUTH_PRIVATE_KEY_PEM"]), public_keys=keyset)
        assert jwt.decode(signer.sign({"sub": "synthetic"}), signer.public_pem_for(kid), algorithms=["RS256"])
    # after a compromise: another key, and no trace of an earlier one
    assert all("AUTH_RETIRED_PUBLIC_KEYS_JSON" not in doc for doc in (compromised, last))
    assert len({doc["AUTH_PRIVATE_KEY_PEM"] for doc in (first, second, compromised, last)}) == 4
    assert compromised["AUTH_SECRET_KEY"] == last["AUTH_SECRET_KEY"]
    shown = res.stdout + res.stderr
    assert all(v not in shown for doc in (first, second, compromised, last) for v in doc.values()) and "AGE-SECRET-KEY" not in shown
    assert "PRIVATE KEY" not in shown and "PUBLIC KEY" not in shown
    history = list((tmp_path / "secrets/history/staging").iterdir())
    assert history and all(re.fullmatch(r"\d{8}T\d{6}Z\.sops\.yaml", p.name) for p in history)


def test_the_runbook_rotates_the_audit_key_with_the_retired_list():
    """WS-03.F4: the services read the retired list since WS-09.11, so a leaked audit key can be replaced."""
    text = RUNBOOK.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| `AUDIT_HMAC_KEY`"))
    assert "not before" not in row and "(#rotate-the-audit-key)" in row
    assert "nothing reads `AUDIT_HMAC_RETIRED_KEYS_JSON`" not in text
    section = " ".join(re.split(r"\n#{2,3} ", text.split("\n### Rotate the audit key\n", 1)[1], maxsplit=1)[0].split())
    for needle in ("AUDIT_HMAC_RETIRED_KEYS_JSON", "--force-recreate", "audit_runtime verify", "/app/docker/entrypoint.sh",
                   "unknown_key", "audit_chain_verify_failed", "(alerting.md#auditchainverifyfailed)", "6 years", "--expect-tip",
                   "new escrow bundle for each custodian"):   # both values are key material (WS-03.10)
        assert needle in section, needle


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_audit_key_blocks_of_the_runbook_keep_the_old_rows_verifiable(sops_tools, tmp_path, registry):
    """The operator's blocks as they stand: a rotation, a second run for a forgotten list, and what each leaves.

    The file is encrypted to a custodian too, as on every strict host (WS-03.10), and stays so.
    """
    rotate, verify, recover = (b.replace("deploy/secrets/", "/work/secrets/") for b in _blocks(RUNBOOK, "Rotate the audit key"))
    assert "audit_runtime verify" in verify   # it needs the running stack, so it is not run here
    new_value = re.search(r"^new_value\(\) \{.*?^\}$", _blocks(RUNBOOK, "Rotate a secret")[1], re.M | re.S).group(0)
    given = secret_values_for_render(registry, "strict")
    (tmp_path / "secrets/history/staging").mkdir(parents=True)
    (tmp_path / "plain.yaml").write_text(yaml.safe_dump({k: given[k] for k in _store()}), encoding="utf-8")
    decrypt = "sops --decrypt --output-type json /work/secrets/staging.sops.yaml"
    old_copy = "/work/secrets/history/staging/20260101T000000Z.sops.yaml"
    assert "/work/secrets/history/staging/20260101T000000Z.sops.yaml" in recover
    script = "\n".join([
        "set -eu", "trap 'chmod -R a+rwX /work' EXIT",
        "age-keygen -o /work/key.txt 2>/dev/null && chmod 0400 /work/key.txt",
        "age-keygen -o /work/escrow.txt 2>/dev/null && chmod 0400 /work/escrow.txt",
        "age-keygen -y /work/escrow.txt > /work/secrets/escrow-recipients.txt",
        'AGE="$(age-keygen -y /work/key.txt),$(cat /work/secrets/escrow-recipients.txt)"',
        r"""printf 'creation_rules:\n  - path_regex: staging\n    age: %s\n' "$AGE" > /work/secrets/.sops.yaml""",
        'sops --encrypt --age "$AGE" /work/plain.yaml > /work/secrets/staging.sops.yaml',
        "export SOPS_AGE_KEY_FILE=/work/key.txt", "FILE=/work/secrets/staging.sops.yaml",
        f"cp $FILE {old_copy}", new_value, rotate, f"{decrypt} > /work/rotated.json",
        # the list was forgotten: a new key without it
        "printf '%s' '\"[]\"' | sops set --value-stdin $FILE '[\"AUDIT_HMAC_RETIRED_KEYS_JSON\"]'",
        recover, recover, f"SOPS_AGE_KEY_FILE=/work/escrow.txt {decrypt} > /work/recovered.json",
        "python -m deploy.render_secrets --check --env staging --sops-file $FILE",
    ])
    res = sops_tools(script, work=tmp_path)
    assert res.returncode == 0, res.stderr[-3000:]
    old = given["AUDIT_HMAC_KEY"]
    rotated, recovered = (json.loads((tmp_path / f"{n}.json").read_text(encoding="utf-8")) for n in ("rotated", "recovered"))
    assert rotated["AUDIT_HMAC_KEY"] != old and recovered["AUDIT_HMAC_KEY"] == rotated["AUDIT_HMAC_KEY"]
    for values in (rotated, recovered):
        assert json.loads(values["AUDIT_HMAC_RETIRED_KEYS_JSON"]) == [old]   # once, however often it is run
    assert {k for k in rotated if rotated[k] != given.get(k, "")} <= {"AUDIT_HMAC_KEY", "AUDIT_HMAC_RETIRED_KEYS_JSON"}
    keyring = AuditKeyring.from_keys(recovered["AUDIT_HMAC_KEY"], [old])
    assert keyring.key_for(AuditKeyring.key_id_for(old)) == old.encode()
    shown = res.stdout + res.stderr
    assert old not in shown and rotated["AUDIT_HMAC_KEY"] not in shown


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_host_render_of_the_deploy_runbook_leaves_a_complete_directory(sops_tools, tmp_path, registry):
    """The command inside the container of DEPLOY.md section 6: first boot, then a second render."""
    block = next(b for b in _blocks(AWS_RUNBOOK, "6.3 Render the secrets") if "render_secrets" in b)
    inner = re.search(r"solace/sops-tools sh -euc '\n(.*?)'", block, re.S).group(1).replace("deploy/secrets/", "/work/")
    given = secret_values_for_render(registry, "strict")
    (tmp_path / "plain.yaml").write_text(yaml.safe_dump({k: given[k] for k in _store()}), encoding="utf-8")
    script = textwrap.dedent("""
        set -eu
        trap 'chmod -R a+rwX /work' EXIT
        age-keygen -o /work/key.txt 2>/dev/null && chmod 0400 /work/key.txt
        sops --encrypt --age "$(age-keygen -y /work/key.txt)" /work/plain.yaml > /work/staging.sops.yaml
        export SOPS_AGE_KEY_FILE=/work/key.txt
    """) + f"({inner})\nstat -c '%n %a %u' /run/secrets/staging/* > /work/one.txt\nsha256sum /run/secrets/staging/* > /work/one.sum\n" \
           f"({inner})\nstat -c '%n %a %u' /run/secrets/staging/* > /work/two.txt\nsha256sum /run/secrets/staging/* > /work/two.sum\n"
    res = sops_tools(script, work=tmp_path)
    assert res.returncode == 0, res.stderr[-2000:]
    one, two = ((tmp_path / f"{n}.txt").read_text(encoding="utf-8") for n in ("one", "two"))
    modes = {Path(n).name: (mode, uid) for n, mode, uid in (line.split() for line in one.splitlines())}
    assert set(modes) == set(given) | set(TLS_FILES) | {KEY_IDS_FILE} and modes[KEY_IDS_FILE] == ("400", "0")
    assert {n: modes[n] for n in TLS_FILES} == {"postgres-ca.crt": ("644", "0"), "server.crt": ("644", "0"), "server.key": ("400", "0")}
    assert one == two and (tmp_path / "one.sum").read_text() == (tmp_path / "two.sum").read_text()


@pytest.mark.integration
@pytest.mark.e2e
def test_the_runbook_changes_the_database_passwords(generated_project):
    """The Postgres block of docs/runbooks/secrets.md, on a stack whose secret files changed as a render changes them."""
    project, sources_ = generated_project, ("POSTGRES_PASSWORD", "POSTGRES_MIGRATOR_PASSWORD", "POSTGRES_SUPERUSER_PASSWORD")
    project.up(["postgres"])
    old = {s: project.secret(s) for s in sources_}
    for source in sources_:
        path = project.secrets_dir / source
        path.chmod(0o600)
        path.write_text(old[source][::-1] + "New", encoding="utf-8")
        path.chmod(0o640)
    block, = (b for b in _blocks(RUNBOOK, "Database passwords") if "ALTER ROLE" in b)
    # `docker compose` as the runbook writes it, on this project; its last line would start the whole stack
    prelude = "docker() { shift; command " + " ".join(f"'{part}'" for part in project._cmd([])) + ' "$@"; }\n'
    *lines, last = block.replace("<PRESENT_TAG>", project.name).splitlines()
    assert last == "docker compose up -d --force-recreate --no-build"
    res = subprocess.run(["bash", "-euc", prelude + "\n".join(lines)], cwd=REPO, env=_scrubbed_env(),  # noqa: S603, S607
                         capture_output=True, text=True, timeout=600, check=False)
    assert res.returncode == 0, res.stderr[-2000:]
    login = ('PGPASSWORD="$(cat /run/secrets/{})" psql -X -h "$(hostname -i)" -U {} -d solace -tAc "select current_user"')
    for user, source in (("solace_app", "POSTGRES_PASSWORD"), ("solace_migrator", "POSTGRES_MIGRATOR_PASSWORD"),
                         ("postgres", "POSTGRES_SUPERUSER_PASSWORD")):
        assert project.secret(source) != old[source]
        assert project.exec("postgres", "sh", "-c", login.format(source, user)).strip() == user
    logs = project._call(["logs", "postgres"]).stdout
    assert all(project.secret(s) not in logs + res.stdout + res.stderr for s in sources_)
