"""MVP-352 (+ D-07, D-17): the deploy runbook ships a git-archive of the checkpoint tree, never a token in a
clone URL, and supplies secrets only through the SOPS render with an off-host age key that is destroyed after use."""
import ast
import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
import zipfile

import pytest
import structlog
import yaml

from deploy.env.registry import (
    SERVICE_KEYS,
    file_secret_sources,
    load_registry,
    secret_values_for_render,
    sources,
)
from deploy.env.scan_env_file import main as scan
from scripts.db.gen_certs import main as gen_certs
from solace_infrastructure.runtime import logging as runtime_logging
from solace_infrastructure.runtime.spec import ServiceRuntimeSpec
from solace_security.rate_limit import _over_limit_body
from tests.deploy.conftest import REPO, _scrubbed_env

DEPLOY = (REPO / "infrastructure/aws-staging/DEPLOY.md").read_text(encoding="utf-8")
BRINGUP = (REPO / "docs/STAGING-BRINGUP.md").read_text(encoding="utf-8")
LIMITATIONS = (REPO / "docs/KNOWN-LIMITATIONS.md").read_text(encoding="utf-8")
SECRETS_RUNBOOK = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
STRICT_FILES = "docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml"
BACKUP_RUNBOOK = (REPO / "docs/runbooks/backup-restore.md").read_text(encoding="utf-8")
SETTINGS_FILE = re.compile(r"/etc/solace/(?:staging|production)\.env\b")


def _section(text, heading):
    return re.split(r"\n## ", text.split(f"\n## {heading}", 1)[1], maxsplit=1)[0]


def _bash_block(text, needle):
    found, = (b for b in re.findall(r"^```bash\n(.*?)^```$", text, re.M | re.S) if needle in b)
    return found


def test_no_token_in_any_clone_url():
    assert not re.search(r"https://[^\s/@]+@github\.com", DEPLOY)


def test_code_arrives_as_a_git_archive_tarball():
    assert "git archive" in DEPLOY and "ArtifactBucketName" in DEPLOY
    assert "git clone" not in DEPLOY and "GIT_ASKPASS" not in DEPLOY


def test_the_host_checks_the_archive_before_it_unpacks_it():
    # the bucket can be written by whoever holds the deployer's keys (section 0.1)
    code = _section(DEPLOY, "5.")
    assert "artifacts/" in code and code.index("sha256sum -c") < code.index("unzip ")


def test_secrets_come_only_from_the_sops_render():
    assert "render_secrets" in DEPLOY and "SOPS_AGE_KEY_FILE" in DEPLOY and "shred -u" in DEPLOY
    assert "SSM-SessionManagerRunShell" in DEPLOY and ".env.prod" not in DEPLOY
    assert not re.search(r"ssm (get|put)-parameter|secretsmanager", DEPLOY, re.I)


def test_the_key_is_written_only_after_the_log_check_and_destroyed_after_the_render():
    code = _section(DEPLOY, "6.")
    steps = ["SSM-SessionManagerRunShell", "stty -echo", "$(cat)", "> /run/solace-age/key.txt", "-m deploy.render_secrets",
             "shred -u /run/solace-age/key.txt", "docker compose up -d --force-recreate"]
    at = [code.index(step) for step in steps]
    assert at == sorted(at)
    assert "send-command" in code and re.search(r"never[^.]*send-command", code, re.I | re.S)
    render = next(b for b in re.findall(r"^```bash\n(.*?)^```$", code, re.M | re.S) if "-m deploy.render_secrets" in b)
    for option in ("--rm", "--network none", "--user 0", ":/src:ro", "type=bind,src=/run/solace-age/key.txt,dst=/run/age/key.txt,readonly",
                   "type=bind,src=/run/secrets,dst=/run/secrets"):
        assert option in render, option


@pytest.mark.parametrize("text", [DEPLOY, SECRETS_RUNBOOK, BRINGUP, BACKUP_RUNBOOK], ids=["DEPLOY", "secrets", "STAGING-BRINGUP", "backup"])
def test_no_documented_command_can_make_docker_create_a_missing_file_as_a_directory(text):
    # `-v` creates a missing source as a root-owned directory; `--mount type=bind` refuses it
    for source in re.findall(r"(?:^|\s)(?:-v|--volume)[ =]\"?([^:\s\"]+):", text):
        assert not source.startswith("/run/") and "." not in source.rsplit("/", 1)[-1], source


# --- the operator's commands, run as they stand in the documents --------------------------------------------------

KEY = "SYNTHETIC-AGE-PRIVATE-KEY-0001"


class _Terminal:
    """An interactive bash on a terminal of its own, as in a Session Manager session."""

    def __init__(self, home):
        master, slave = os.openpty()
        self.history = home / "history"
        env = _scrubbed_env() | {"HOME": str(home), "HISTFILE": str(self.history), "PS1": "READY> ", "TERM": "dumb"}
        self._proc = subprocess.Popen(["setsid", "--ctty", "bash", "--norc", "--noprofile", "-i"], env=env, cwd=home,  # noqa: S603, S607
                                      stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        self._fd, self.shown = master, ""

    def type(self, text):
        os.write(self._fd, text.encode())

    def read_until(self, pattern, timeout=20.0):
        """What the terminal shows from here on, up to ``pattern``; False when it does not come."""
        start, end = len(self.shown), time.monotonic() + timeout
        while not re.search(pattern, self.shown[start:]):
            if not select.select([self._fd], [], [], max(0.0, end - time.monotonic()))[0]:
                return False
            try:
                self.shown += os.read(self._fd, 65536).decode(errors="replace").replace("\r", "")
            except OSError:      # the shell has ended
                return False
        return True

    def leave(self):
        """End the shell the normal way, so that it writes its history."""
        self.type("exit\n")
        self.read_until("(?!)", timeout=10)
        self._proc.wait(timeout=10)

    def close(self):
        self._proc.kill()
        self._proc.wait(timeout=10)
        os.close(self._fd)


@pytest.fixture
def terminal(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    shell = _Terminal(home)
    assert shell.read_until("READY> ")
    yield shell
    shell.close()


def _key_command(run):
    return _bash_block(_section(DEPLOY, "6."), "stty -echo").replace("/run/solace-age", f"{run}/solace-age")


ASKS_FOR_THE_KEY = r"(?m)^Paste the key"
needs_terminal = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("setsid") is None, reason="needs bash and setsid")


@needs_terminal
@pytest.mark.parametrize("state", ["fresh", "an-old-key", "a-directory-in-its-place", "nothing-can-be-written"])
def test_a_pasted_key_never_reaches_the_prompt_the_screen_or_the_history(tmp_path, terminal, state):
    run = tmp_path / "run"
    target = run / "solace-age/key.txt"
    if state == "nothing-can-be-written":
        run.write_text("a file, so that no directory can be made below it", encoding="utf-8")
    elif state == "a-directory-in-its-place":        # what `docker run -v` leaves when the key is not there
        target.mkdir(parents=True)
    elif state == "an-old-key":
        target.parent.mkdir(parents=True)
        target.write_text("old", encoding="utf-8")
        target.chmod(0o400)
    terminal.type(_key_command(run))
    asked = terminal.read_until(ASKS_FOR_THE_KEY, timeout=10)
    terminal.type(f"{KEY}\n")
    time.sleep(0.5)                                   # Enter first, then Ctrl-D, as a person does
    terminal.type("\x04")
    terminal.read_until(r"READY> ", timeout=10)
    assert KEY not in terminal.shown, "the key was shown"
    terminal.type("echo visible-$((40 + 2))\n")
    assert terminal.read_until(r"visible-42")
    terminal.leave()
    assert not terminal.history.exists() or KEY not in terminal.history.read_text(encoding="utf-8")
    assert asked, "nothing told the operator when to paste"
    assert "echo visible-$((40 + 2))" in terminal.shown, "the terminal stays blind"
    if state == "nothing-can-be-written":
        assert re.search(r"(?m)^The key was NOT stored", terminal.shown)
        return
    assert re.search(r"(?m)^The key is in place", terminal.shown)
    assert target.read_text(encoding="utf-8") == f"{KEY}\n"
    assert (target.stat().st_mode & 0o777, target.parent.stat().st_mode & 0o777) == (0o400, 0o700)


@needs_terminal
def test_a_key_that_is_pasted_too_late_is_not_kept_in_the_history(tmp_path, terminal):
    terminal.type(_key_command(tmp_path / "run"))
    terminal.read_until(ASKS_FOR_THE_KEY, timeout=10)
    terminal.type("\x04")                             # Ctrl-D before the paste
    assert terminal.read_until(r"READY> ")
    terminal.type(f"{KEY}\n")
    assert terminal.read_until("command not found")
    terminal.leave()
    assert not terminal.history.exists() or KEY not in terminal.history.read_text(encoding="utf-8")
    assert re.search(r"(?m)^The key was NOT stored", terminal.shown)


@needs_terminal
def test_an_interrupted_paste_gives_the_terminal_back(tmp_path, terminal):
    terminal.type(_key_command(tmp_path / "run"))
    assert terminal.read_until(ASKS_FOR_THE_KEY, timeout=10)
    terminal.type("\x03")
    assert terminal.read_until(r"READY> ")
    terminal.type("echo visible-$((40 + 2))\n")
    assert terminal.read_until("visible-42")
    assert "echo visible-$((40 + 2))" in terminal.shown
    assert not (tmp_path / "run/solace-age/key.txt").exists()


def _on_this_machine(command, image, base):
    """A documented host command with its host paths under ``base`` and the test's image; its container side is unchanged."""
    for old, new in (("cd /opt/solace ", f"cd {REPO} "), ("-v /opt/solace:", f"-v {REPO}:"), ("src=/run/", f"src={base}/"),
                     ("/run/solace-age", f"{base}/solace-age"), ("solace/sops-tools ", f"{image} ")):
        command = command.replace(old, new)
    # a test directory is no mount point
    return subprocess.run(["bash", "-c", "mountpoint() { :; }\n" + command], env=_scrubbed_env(), stdin=subprocess.DEVNULL,  # noqa: S603, S607
                          capture_output=True, text=True, timeout=300, check=False)


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_render_without_the_key_file_leaves_nothing_on_the_host(_sops_tools_image, tmp_path):
    (tmp_path / "secrets").mkdir()
    res = _on_this_machine(_bash_block(_section(DEPLOY, "6."), "-m deploy.render_secrets"), _sops_tools_image, tmp_path)
    left = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert res.returncode != 0 and left == ["secrets"], (res.returncode, left)
    assert "key.txt" in res.stderr      # it says what is missing


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_certificate_renewal_needs_no_key_and_leaves_no_trace_of_one(_sops_tools_image, tmp_path, capsys):
    block = _bash_block(SECRETS_RUNBOOK, "gen_certs --out /run/secrets/staging --san postgres --force")
    assert "age" not in re.sub(r"--mount|staging", "", block).replace("Usage", "").lower()
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    res = _on_this_machine(block, _sops_tools_image, tmp_path)     # after a reboot there is nothing to renew: render first
    assert res.returncode != 0 and not list(secrets_dir.iterdir())

    staging = secrets_dir / "staging"
    assert gen_certs(["--out", str(staging), "--san", "postgres"]) == 0
    (staging / "REDIS_PASSWORD").write_text("synthetic", encoding="utf-8")
    old = (staging / "postgres-ca.crt").read_bytes()
    res = _on_this_machine(block, _sops_tools_image, tmp_path)
    assert res.returncode == 0, res.stderr[-2000:]
    assert (staging / "postgres-ca.crt").read_bytes() != old
    assert (staging / "server.key").stat().st_mode & 0o777 == 0o400
    assert {p.name for p in staging.iterdir()} == {"postgres-ca.crt", "server.crt", "server.key", "REDIS_PASSWORD"}
    assert (staging / "REDIS_PASSWORD").read_text(encoding="utf-8") == "synthetic"
    assert [p.name for p in tmp_path.iterdir()] == ["secrets"]


ENC = "ENC[AES256_GCM,data:{},iv:BBBB,tag:CCCC,type:str]"


ESCROW = "age1" + "e" * 58     # a synthetic recipient, not a real key


def _sops_file(data="AAAA", **change):
    rows = sources(load_registry(), "strict")
    doc = {s: ENC.format(data) for s in file_secret_sources(load_registry(), "strict") if any(r.required_in_strict for r in rows[s])}
    return yaml.safe_dump(doc | change | {"sops": {"age": [{"recipient": r, "enc": "synthetic"} for r in ("age1" + "q" * 58, ESCROW)]}})


LINUX = {"core.autocrlf": "false"}
WINDOWS = {"core.autocrlf": "true"}         # the default of Git for Windows, and the setting of the owner's machine


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(("config", "disk_newline"), [
    (LINUX, "\n"),
    (WINDOWS, "\n"),                                          # just written by sops in the tools container
    (WINDOWS, "\r\n"),                                        # written by a checkout
    ({"core.autocrlf": "input"}, "\n"),
    ({"core.autocrlf": "false", "core.eol": "crlf", "core.attributesFile": "../attributes"}, "\n"),
], ids=["linux", "windows", "windows-checkout", "input", "own-attributes"])
@pytest.mark.parametrize(("in_tree", "on_disk", "ships"), [
    (_sops_file(), _sops_file(), True),
    (_sops_file(), _sops_file("ROTATED0"), False),            # the checkpoint is older than the rotation
    (_sops_file(AUTH_SECRET_KEY="plain-value-oops"), _sops_file(), False),
    (None, _sops_file(), False),
    (_sops_file(AUTH_SECRET_KEY="plain-value-oops"), _sops_file(AUTH_SECRET_KEY="plain-value-oops"), False),
], ids=["same", "stale-tree", "plaintext-in-tree", "not-in-tree", "refused-by-the-check"])
def test_only_a_tree_with_the_checked_secrets_is_uploaded(tmp_path, in_tree, on_disk, ships, config, disk_newline):
    repo, file = tmp_path / "repo", tmp_path / "repo/deploy/secrets/staging.sops.yaml"
    file.parent.mkdir(parents=True)
    file.with_name("escrow-recipients.txt").write_text(ESCROW + "\n", encoding="utf-8")
    file.with_name(".sops.yaml").write_text("creation_rules:\n  - path_regex: staging\\.sops\\.yaml$\n    age: age1" + "q" * 58 + f",{ESCROW}\n", encoding="utf-8")
    (repo / "README").write_text("synthetic\ntext\n", encoding="utf-8", newline=disk_newline)
    (tmp_path / "attributes").write_text("* text=auto\n", encoding="utf-8")
    env = {k: v for k, v in _scrubbed_env().items() if not k.startswith("GIT_")} | {"PYTHONPATH": str(REPO), "PROFILE": "none"}

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603, S607
    if in_tree is not None:
        file.write_text(in_tree, encoding="utf-8", newline=disk_newline)
    git("init", "-q")
    for name, value in config.items():
        git("config", name, value)
    git("add", "-A")
    tree = git("write-tree")
    file.write_text(on_disk, encoding="utf-8", newline=disk_newline)

    log = tmp_path / "aws.log"
    block = _bash_block(_section(DEPLOY, "5."), " archive --format=zip").replace("<TREE_ID>", tree).replace("/tmp/", f"{tmp_path}/")  # noqa: S108
    (tmp_path / f"{tree}.zip").write_text("left by an earlier attempt", encoding="utf-8")
    stubs = f"aws() {{ echo \"$*\" >> '{log}'; echo bucket; }}\npython() {{ '{sys.executable}' \"$@\"; }}\n"
    res = subprocess.run(["bash", "-c", stubs + block], cwd=repo, env=env, stdin=subprocess.DEVNULL,  # noqa: S603, S607
                         capture_output=True, text=True, timeout=120, check=False)
    uploads = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("s3 cp")]
    assert (bool(uploads), res.returncode == 0) == (ships, ships), res.stdout + res.stderr
    assert not ships or re.search(rf"^[0-9a-f]{{64}}  .*{tree}\.zip$", res.stdout, re.M)
    assert "plain-value-oops" not in res.stdout + res.stderr
    if ships:       # the host gets the tree as git stores it, whatever the workstation does with line ends
        with zipfile.ZipFile(tmp_path / f"{tree}.zip") as archive:
            assert archive.read("README") == b"synthetic\ntext\n"
            assert archive.read("deploy/secrets/staging.sops.yaml") == in_tree.encode()
    elif "plain-value-oops" not in on_disk:     # the check passed, so the comparison has to say why it stops
        assert "nothing was uploaded" in res.stderr


def test_a_new_secret_reaches_the_containers():
    # hand-off of WS-03.7: a plain `up -d` and a restart keep the old value
    commands = [c for t in (DEPLOY, BRINGUP) for c in re.findall(r"^\s*(?:docker compose|compose) .*\bup\b.*$", t, re.M)]
    assert commands and all("--force-recreate" in c or "--wait postgres" in c or "--build" in c for c in commands), commands
    assert "docker compose up -d --force-recreate" in BRINGUP


def test_the_operator_looks_at_waiting_crisis_events_and_at_the_watcher_first():
    code = _section(DEPLOY, "6.")
    assert "event_outbox" in code and "orchestrator-service" in code and code.index("event_outbox") < code.index("--force-recreate")
    before = code[:code.index("docker compose up -d --force-recreate")]
    assert re.search(r"outside the stack", before) and "Alertmanager" in before


def test_after_a_reboot_the_operator_renders_again():
    code = " ".join(_section(DEPLOY, "6.").split())
    assert "reboot" in code and "recover" in code and "do not start" in code


def test_secrets_runbook_documents_rotation_and_rekey():
    text = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
    for needle in ("SOPS_AGE_KEY_FILE", "age-keygen", "--check", "updatekeys", "sops rotate",
                   "deploy/secrets/history/", "0400", "reboot", "sops --config deploy/secrets/.sops.yaml edit",
                   "ENCRYPTION_RETIRED_KEYS_JSON", "gen_certs"):
        assert needle in text, needle


def test_the_secrets_runbook_warns_about_every_key_that_cannot_change():
    text = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("|") and "ENCRYPTION_SEARCH_HASH_SALT" in line)
    for name in ("FERNET_TOKEN_KEY", "FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY"):
        assert name in row
    assert "Do not change" in row


def test_the_rotation_table_covers_every_secret_of_the_file(registry):
    # a re-key after a compromise replaces every value "with the table above"
    section = SECRETS_RUNBOOK.split("\n### Rotate a secret\n", 1)[1].split("\n### ", 1)[0]
    named = {n for line in section.splitlines() if line.startswith("| `") for n in re.findall(r"`([\w.<>]+)`", line.split("|")[1])}
    assert "SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>" in named
    named = named - {"SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>"} | set(SERVICE_KEYS.values())
    assert named == set(file_secret_sources(registry, "strict"))


def test_the_shared_secret_row_does_not_claim_to_revoke_a_token():
    """Strict signs and accepts nothing with it (WS-07.10): whoever rotates it after a leak has revoked nothing."""
    rows = {line.split("`")[1]: line for line in SECRETS_RUNBOOK.splitlines() if line.startswith("| `")}
    shared = rows["AUTH_SECRET_KEY"]
    assert "Service tokens only" not in shared and "**Revokes no token**" in shared
    assert "`SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>`" in shared and "`AUTH_PRIVATE_KEY_PEM`" in shared
    assert "After a leak" in rows["SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>"]


def test_the_signing_key_row_says_what_a_compromise_needs():
    row = next(line for line in SECRETS_RUNBOOK.splitlines() if line.startswith("| `AUTH_PRIVATE_KEY_PEM`"))
    for needle in ("new_jwt_key", "AUTH_RETIRED_PUBLIC_KEYS_JSON", "new_signing_key AUTH_PRIVATE_KEY_PEM", "compromise", "at once"):
        assert needle in row, needle
    # the key id and the keyset follow the key: a setting for them would do nothing in strict
    assert "/etc/solace/staging.env" not in row
    rekey = SECRETS_RUNBOOK.split("\n### Re-key after a compromise\n", 1)[1].split("\n## ", 1)[0]
    assert "never with `new_jwt_key`" in " ".join(rekey.split())


@pytest.mark.parametrize("name", ["docs/runbooks/secrets.md", "infrastructure/aws-staging/DEPLOY.md", "docs/STAGING-BRINGUP.md",
                                  "docs/runbooks/backup-restore.md"])
def test_no_documented_command_prints_a_secret(name):
    blocks = "\n".join(re.findall(r"^ *```bash\n(.*?)^ *```$", (REPO / name).read_text(encoding="utf-8"), re.M | re.S))
    assert not re.search(r"print\(['\"][A-Z_]+=", blocks)
    assert "generate_jwt_keys" not in (REPO / name).read_text(encoding="utf-8")     # that script prints the private key
    for line in blocks.splitlines():
        # a decrypted file only ever goes into a pipe
        assert not re.search(r"sops (?:--)?decrypt", line) or "|" in line or line.rstrip().endswith("\\"), line
        assert not re.search(r"\bcat /run/(?:secrets|solace-age)", line) or "PASSWORD=" in line, line


@pytest.mark.parametrize("name", ["docs/runbooks/secrets.md", "infrastructure/aws-staging/DEPLOY.md", "docs/STAGING-BRINGUP.md",
                                  "docs/runbooks/backup-restore.md"])
@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_every_documented_bash_block_parses(name):
    text = (REPO / name).read_text(encoding="utf-8")
    for block in re.findall(r"^```bash\n(.*?)^```$", text, re.M | re.S):
        block = re.sub(r"<[A-Z][A-Z0-9_]*>", "PLACEHOLDER", block)
        res = subprocess.run(["bash", "-n"], input=block, capture_output=True, text=True, timeout=30, check=False)  # noqa: S603, S607
        assert res.returncode == 0, f"{res.stderr}\n{block}"


# --- the settings file --------------------------------------------------------------------------------------------


def _settings_block():
    block = next(b for b in re.findall(r"^```\n(.*?)^```$", BRINGUP, re.M | re.S) if b.startswith("ENVIRONMENT="))
    pairs = [line.split("=", 1) for line in block.splitlines() if line and not line.startswith("#")]
    return block, dict(pairs)


def test_the_settings_file_of_the_runbook_names_every_required_setting_and_no_secret(registry):
    _, settings = _settings_block()
    strict = sources(registry, "strict")
    required = {s for s, rows in strict.items() if not rows[0].secret and any(r.required_in_strict for r in rows)}
    assert required <= set(settings), required - set(settings)
    assert set(settings) <= {s for s, rows in strict.items() if not rows[0].secret}
    assert settings["SOLACE_SECRETS_DIR"] == "/run/secrets/staging"


def test_the_settings_file_of_the_runbook_renders_the_strict_stack(render, registry):
    block, settings = _settings_block()
    secret = {r.source for r in registry if r.secret}
    base = set(render("strict").env) - secret
    config = render("strict", environment="staging", overrides={k: v for k, v in settings.items() if k != "SOLACE_SECRETS_DIR"},
                    drop=tuple(sorted(base - set(settings) - {"SOLACE_SECRETS_DIR"})),
                    fragments=("docker-compose.observability.yml", "docker-compose.backup.yml")).config
    assert config["services"]["safety-service"]["environment"]["ENVIRONMENT"] == "staging"
    assert set(secret_values_for_render(registry, "strict")) <= set(config["configs"])


def test_the_scan_refuses_the_settings_block_until_the_operator_has_chosen(tmp_path, capsys):
    block, settings = _settings_block()
    path = tmp_path / "staging.env"
    path.write_text(block, encoding="utf-8")
    assert scan([str(path)]) == 1
    named = set(re.findall(r"^(\w+): still holds the placeholder", capsys.readouterr().out, re.M))
    assert named == {k for k, v in settings.items() if "REPLACE_AT_DEPLOY" in v} >= {"BEDROCK_MODEL_ID", "DOMAIN",
                                                                                     "NOTIFICATION_FALLBACK_ONCALL_EMAIL"}
    path.write_text(block.replace("REPLACE_AT_DEPLOY", "chosen"), encoding="utf-8")
    assert scan([str(path)]) == 0


@pytest.mark.parametrize("name", [
    "infrastructure/aws-staging/DEPLOY.md", "docs/STAGING-BRINGUP.md", "docs/KNOWN-LIMITATIONS.md", "docs/runbooks/alerting.md",
    "docs/runbooks/secrets.md", "docs/runbooks/backup-restore.md", "docker-compose.prod.yml", "docker-compose.observability.yml",
    "docker-compose.backup.yml"])
def test_no_deploy_text_names_the_retired_env_file(name):
    text = (REPO / name).read_text(encoding="utf-8")
    assert not re.search(r"\.?env\.prod", text)
    if name != "docs/KNOWN-LIMITATIONS.md":
        assert SETTINGS_FILE.search(text)


def test_the_runbooks_start_the_same_four_files():
    # without the third one nobody is mailed when an alert fires (docs/runbooks/alerting.md), without the fourth nothing
    # is backed up (docs/runbooks/backup-restore.md)
    for text in (DEPLOY, BRINGUP, BACKUP_RUNBOOK):
        assert f"export COMPOSE_FILE={STRICT_FILES}" in text and "export COMPOSE_ENV_FILES=/etc/solace/staging.env" in text


# --- backups (WS-03.9, WS-03.16) ---------------------------------------------------------------------------------


def _step(text, heading):
    return " ".join(re.split(r"\n#{2,3} ", text.split(f"\n### {heading}", 1)[1], maxsplit=1)[0].split())


def test_the_deploy_runbook_makes_the_backup_target_before_the_first_start():
    # compose never creates it, so the first `up` fails without it
    code = _section(DEPLOY, "6.")
    assert code.index("install -d -m 0700 /mnt/solace-backup/postgres") < code.index("docker compose up -d --wait postgres")
    _, settings = _settings_block()
    assert settings["BACKUP_TARGET_DIR"] == "/mnt/solace-backup/postgres"


def test_no_app_starts_on_a_restored_database_before_four_checks():
    text = _step(BACKUP_RUNBOOK, "Before the services start again")
    for needle in ("event_outbox", "page", "erased", "again", "Database passwords", "secrets.md", "Redis", "AUTH_PRIVATE_KEY_PEM", "revoked"):
        assert needle in text, needle
    # AUTH_SECRET_KEY signs no user token in strict (D-03): its rotation would let the revoked sessions live, and so would
    # a planned rotation of the user key, which keeps the old one valid
    assert "AUTH_SECRET_KEY" not in text and "never with `new_jwt_key`" in text
    order = BACKUP_RUNBOOK
    assert order.index("\n### Before the services start again") < order.index("docker compose up -d --force-recreate")


def test_the_backup_runbook_names_every_command_exit_code_and_promise():
    for needle in ("backup-now", "restore-latest", "status", "age-metric", "pg-restore", "--target-time", "--backup-id", "--wipe",
                   "BackupStale", "WalArchiveStale", "15 minutes", "4 hours", "35 days", "every month", "BACKUP_ENCRYPTION_KEY",
                   "docker compose stop pg-backup", "Kafka", "Weaviate", "D-24"):
        assert needle in BACKUP_RUNBOOK, needle
    for code in ("0", "1", "2", "3", "64"):
        assert re.search(rf"^\| `{code}` \|", BACKUP_RUNBOOK, re.M), code


def test_no_backup_command_removes_a_volume_by_the_whole_stack():
    # `down -v` deletes every volume of the project, the WAL that waits for its backup included
    assert "down -v" not in "\n".join(re.findall(r"^ *```bash\n(.*?)^ *```$", BACKUP_RUNBOOK, re.M | re.S))


def test_limitations_name_what_the_backup_does_not_cover():
    text = _limitation("### 3.8")
    for needle in ("Redis", "Kafka", "Weaviate", "same disk", "S3", "35 days", "erased", "BACKUP_ENCRYPTION_KEY", "backup-restore.md"):
        assert needle in text, needle


# --- the limitations ----------------------------------------------------------------------------------------------


def _limitation(title):
    return " ".join(re.split(r"\n#{2,3} ", LIMITATIONS.split(title, 1)[1], maxsplit=1)[0].split())


def test_limitations_name_the_residual_risks_of_the_secret_store():
    text = _limitation("### 3.2")
    for needle in ("SOPS", "age", "reboot", "hop limit 2", "instance role", "workstation", "re-key", "secrets.md"):
        assert needle in text, needle


def test_limitations_say_which_crisis_resources_every_user_is_shown():
    # D-29, R-12-12: the text says what a user sees today, not what the registry could serve
    from solace_clinical.resources import CRISIS_RESOURCES_FALLBACK, supported_locales
    text = _limitation("(D-29)")
    assert supported_locales() == {"en-US"} and "en-US" in text
    assert "Find A Helpline" in text and "local emergency number" in text and "D-31" in text
    assert CRISIS_RESOURCES_FALLBACK._name in text and "clinician" in text
    assert "with the US resources (988, 741741, 911); a profile with the region US gets them in any language" in text
    assert "Any other locale gets a generic fallback" in text
    assert "The orchestrator and the therapy service show the crisis resources of that locale" in text
    assert "those of the rate limit included" in text
    assert "`en`" in text and "`es-US`" in text and "does not say where the user is" in text
    assert "Do not admit a user from another country before that country has clinician-verified resources" in text


def test_the_safety_service_alone_does_not_use_a_users_locale():
    """What KNOWN-LIMITATIONS 1.6 says. When this fails, another service uses the locale: rewrite 1.6 with it."""
    path = "/api/v1/orchestrator/batch"
    assert all(number in str(_over_limit_body(path)) for number in ("988", "741741", "911"))
    assert "988" not in str(_over_limit_body(path, "fr-FR")) and "findahelpline" in str(_over_limit_body(path, "fr-FR"))
    assert _over_limit_body(path, "es-US") == _over_limit_body(path)
    assert _over_limit_body(path, "en") == _over_limit_body(path, "fr-FR")
    readers = {}
    for service in ("orchestrator_service", "safety_service", "therapy_service"):
        files = list((REPO / "services" / service / "src").rglob("*.py"))
        assert len(files) > 5
        readers[service] = any(
            isinstance(node, ast.Attribute) and node.attr in ("locale", "loc") and isinstance(node.ctx, ast.Load)
            for file in files for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))))
    assert readers == {"orchestrator_service": True, "safety_service": False, "therapy_service": True}


def test_no_log_line_of_a_429_ties_a_locale_to_a_request(capsys, monkeypatch):
    """The logging chain of a service adds the ids of the request, and they lead to the user (WS-11.21)."""
    monkeypatch.setattr(runtime_logging, "_route_stdlib_logging", lambda *_: None)
    monkeypatch.setattr(runtime_logging, "_capture_warnings", lambda: None)
    before = structlog.get_config()
    try:
        runtime_logging.configure_service_logging(
            ServiceRuntimeSpec(service_name="orchestrator-service", environment="production"))
        with structlog.contextvars.bound_contextvars(request_id="0b7e2a10-0000-4000-8000-00000000000a"):
            _over_limit_body("/api/v1/orchestrator/chat", "fr-FR")
    finally:
        structlog.configure(**before)
    (line,) = (json.loads(row) for row in capsys.readouterr().out.splitlines() if "locale_fallback" in row)
    assert line["request_id"] and line["reason"] == "unsupported_locale"
    assert "fr-fr" not in repr(line).lower().replace("_", "-")


def test_registry_example_points_at_the_tmpfs():
    row = next(v for v in load_registry() if v.name == "SOLACE_SECRETS_DIR")
    assert row.example == "/run/secrets/staging" and "/run/solace/secrets" not in row.notes


def test_the_backup_runbook_keeps_the_archived_files_of_an_older_key():
    # WS-03.9-R3-CRITICAL-1: only the file under the old key fits the base backups from before the rotation.
    [row] = [line for line in BACKUP_RUNBOOK.splitlines() if line.startswith("| `is not shipped: the archived")]
    older = row.split("older than the last key rotation", 1)[1].split("Its own key cannot open it", 1)[0]
    assert "Leave it in `wal/`" in older and "ove it out" not in older
    assert "keep it until a restore is proved" in row
