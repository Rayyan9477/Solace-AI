"""MVP-352 (+ D-07, D-17): the deploy runbook ships a git-archive of the checkpoint tree, never a token in a
clone URL, and supplies secrets only through the SOPS render with an off-host age key that is destroyed after use."""
import ast
import json
import os
import re
import secrets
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
    APP_SERVICES,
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


# --- after a restore (WS-03.F7) ------------------------------------------------------------------------------------

LIST = "/etc/solace/restore-list.json"
ONBOARDING = (REPO / "docs/runbooks/clinician-onboarding.md").read_text(encoding="utf-8")


def _raw_step(text, heading):
    return re.split(r"\n#{2,3} ", text.split(f"\n### {heading}", 1)[1], maxsplit=1)[0]


def _in_order(text, *needles):
    at = -1
    for needle in needles:
        found = text.find(needle, at + 1)
        assert found > at, f"{needle!r} is missing, or comes too early"
        at = found


def test_what_a_restore_loses_is_written_down_before_it_and_while_nobody_can_change_it():
    choose = _raw_step(BACKUP_RUNBOOK, "Choose the point")
    _in_order(choose, "docker compose stop caddy", "scripts.restore_list --since", "scripts.restore_list --compare")
    assert LIST in choose and "ids, times and flags" in " ".join(choose.split())
    # when the old database is gone
    flat = " ".join(choose.split())
    assert "15 minutes" in flat and re.search(r"[Rr]estore everything first", flat) and "fallback mailbox" in flat


def _as_operator(tmp_path, block, docker):
    """Run a block of the runbook with another ``docker`` and with /etc/solace and /opt/solace in ``tmp_path``."""
    (tmp_path / "etc").mkdir(exist_ok=True)
    (tmp_path / "opt/scripts/db").mkdir(parents=True, exist_ok=True)
    script = f"docker() {{\n{docker}\n}}\n" + block.replace("/etc/solace", f"{tmp_path}/etc").replace("/opt/solace", f"{tmp_path}/opt")
    return subprocess.run(["bash", "-c", script], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)  # noqa: S603, S607


def test_the_list_is_for_root_only_and_a_second_run_does_not_replace_it(tmp_path):
    """After the restore the same command would write an empty list over the only copy."""
    block = _bash_block(_raw_step(BACKUP_RUNBOOK, "Choose the point"), "set -C")
    block = block.replace("<TARGET_TIME>", "2026-12-25T09:30:00Z")
    first = _as_operator(tmp_path, block, """case "$*" in *--since*) echo '{"first": 1}';; esac""")
    path = tmp_path / "etc/restore-list.json"
    assert path.read_text(encoding="utf-8") == '{"first": 1}\n', first.stderr
    assert path.stat().st_mode & 0o777 == 0o600
    _as_operator(tmp_path, block, """case "$*" in *--since*) echo '{"second": 1}';; esac""")
    assert "first" in path.read_text(encoding="utf-8")


DEPLOY_RUNBOOK = (REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8")


def _list_blocks():
    """Every block of the runbooks that writes the first list."""
    return [block for text in (BACKUP_RUNBOOK, DEPLOY_RUNBOOK) for block in re.findall(r"```bash\n(.*?)```", text, re.S)
            if "scripts.restore_list --since" in block and "--also" not in block]


def test_a_refused_list_leaves_no_file_in_the_way_of_the_next_try(tmp_path):
    """The shell opens the file before the command runs: an empty one would refuse the repeat, and --also could not read it."""
    blocks = _list_blocks()
    assert len(blocks) == 3   # before a restore, at a rollback, and when the new release keeps Postgres from starting
    for number, block in enumerate(blocks):
        home = tmp_path / str(number)
        home.mkdir()
        block = re.sub(r"<\w+>", "2026-12-25T09:30:00Z", block)
        path = home / "etc/restore-list.json"
        refused = _as_operator(home, block, """case "$*" in *--since*) return 2;; esac""")
        assert not path.exists(), refused.stderr
        again = _as_operator(home, block.replace("--since", "--first --since"), """case "$*" in *--first*) echo '{"first": 1}';; esac""")
        assert path.read_text(encoding="utf-8") == '{"first": 1}\n', again.stderr
        kept = _as_operator(home, block, """case "$*" in *--since*) return 2;; esac""")
        assert path.read_text(encoding="utf-8") == '{"first": 1}\n' and "cannot overwrite" in kept.stderr


def test_the_runbook_says_what_to_do_when_the_list_is_refused():
    [refusal] = [part for part in re.split(r"\n(?=- |\n)", _raw_step(BACKUP_RUNBOOK, "Choose the point"))
                 if "`this database was restored after that time`" in part]
    flat = " ".join(refusal.split())
    assert "nothing was written" in flat and "a-second-restore-in-the-same-incident" in flat
    assert re.search(r"repeat the block with `--since <TARGET_TIME> --first`", flat)


def test_a_restore_to_a_later_time_than_the_first_names_the_older_timeline():
    """The newer timeline accepts that time and gives the same too early database again (test_ws03_f7_second_restore.py)."""
    flat = {name: " ".join(text.split()) for name, text in (
        ("second", _raw_step(BACKUP_RUNBOOK, "Choose the point").split("#### A second restore", 1)[1]), ("check", _points()[2]))}
    for name, text in flat.items():
        assert "`--timeline <n>`" in text and "recovered_to" in text, name
        assert "`restoring ..., timeline <n>`" in text, name   # where the number comes from
    [late] = [part for part in re.split(r"\n(?=- )", _points()[2]) if "begins_too_late" in part]
    late = " ".join(late.split())
    # the option belongs to both ways out, so it comes before the choice
    _in_order(late, "`--timeline <n>`", "`since=`", "without `--target-time`", "a-second-restore-in-the-same-incident")
    row = next(line for line in BACKUP_RUNBOOK.splitlines() if line.startswith("| `the present database is on timeline"))
    assert "later" in row and "older number" in row
    log = (REPO / "deploy/backup/solace-restore.sh").read_text(encoding="utf-8")
    assert 'log "restoring $backup_id, timeline $FOLLOW"' in log


def test_the_older_timeline_is_only_for_a_time_before_the_first_restore_was_made():
    """What was written after that moment is on the newer one alone (test_ws03_f7_second_restore.py). So every place that sends
    the operator to the older timeline says up to when it reaches, and what to do for a time after that."""
    second = _raw_step(BACKUP_RUNBOOK, "Choose the point").split("#### A second restore", 1)[1]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in second.splitlines() if line.startswith("| ")][1:]
    assert len(rows) == 3
    before, between, after = rows
    assert before[0].startswith("A time before") and "Leave it out" in before[1]
    assert "the moment when you made the first restore" in between[0] and "everything up to that moment" in between[0]
    assert "`--timeline <n>`" in between[1]
    assert after[0].startswith("A time after you made the first restore") and "Leave it out" in after[1] and "newer" in after[1]

    parts = [" ".join(part.split()) for part in re.split(r"\n(?=- |\n|\| )", BACKUP_RUNBOOK)]

    def place(start):
        [found] = [part for part in parts if part.startswith(start)]
        return found

    for start in ("- `pg-restore` does the same", "**`--timeline <n>`** follows", "| `the present database is on timeline"):
        text = place(start)
        assert re.search(r"before the moment when (you made it|it was made)", text), start
        assert re.search(r"after (you made it|it was made)", text) and re.search(r"leave (the option|it) out|newer number", text), start
        assert "a-second-restore-in-the-same-incident" in text, start
    # the refusal of a time after it offers "none for everything", which would be everything up to the first restore only
    refused = place("| `the target time is later than the last archived change")
    assert re.search(r"after (you made|an earlier restore was made)", refused) and "leave `--timeline` out" in refused
    # the check of the restored time must not send to the older one for every time
    [look] = [part for part in re.split(r"\n(?=- )", _points()[2]) if "Look first that" in part]
    assert "`--timeline <n>`" not in look and "a-second-restore-in-the-same-incident" in look


def test_after_more_than_one_restore_the_number_comes_from_the_manifest():
    """Every restore begins a timeline of its own, a wrong one too. Then "the newer one" of the table is the wrong one, and the
    question that the script asks without the option leads back to it (WS-03.F7-R3-CRITICAL-1)."""
    second = _raw_step(BACKUP_RUNBOOK, "Choose the point").split("#### A second restore", 1)[1]
    before_the_table = " ".join(second.split("\n| What you want back", 1)[0].split())
    assert "The table is for **one** earlier restore" in before_the_table and "a wrong one included" in before_the_table
    rule = before_the_table.split("The table is for **one** earlier restore", 1)[1]
    assert "always give `--timeline <n>`" in rule and "`completed_at`" in rule and "`manifest.json`" in rule
    # A wrong restore has just been made at both places, so neither may send the operator to the table.
    [look] = [part for part in re.split(r"\n(?=- )", _points()[2]) if "Look first that" in part]
    [refused] = [line for line in BACKUP_RUNBOOK.splitlines() if line.startswith("| `the target time is later than the last arch")]
    for text in (" ".join(look.split()), refused):
        assert "more than one restore" in text and "the table" not in text


SECRETS_RUNBOOK = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
EVERYTHING = re.compile(r"docker compose up(?: --?[a-z-]+)*[ \t]*(?=`|\n|$)")   # an ``up`` that names no service


def _points():
    """The points of the checklist, by number."""
    text = _raw_step(BACKUP_RUNBOOK, "Before the services start again")
    return {int(part.split(".", 1)[0]): part for part in re.split(r"\n\*\*(?=\d+\. )", text)[1:]}


def test_the_runbook_knows_what_the_restore_says_about_the_times_of_a_timeline():
    """WS-08.F4: it refuses a timeline that does not hold the asked time, and cannot when no time was asked for."""
    script = (REPO / "deploy/backup/solace-restore.sh").read_text(encoding="utf-8")
    second = " ".join(_raw_step(BACKUP_RUNBOOK, "Choose the point").split("#### A second restore", 1)[1].split())
    for said, code in (("does not hold the target time", "timeline $FOLLOW does not hold the target time"),
                       ("`Only --timeline <n> holds the target time`", 'ADVICE="Only $fits holds the target time'),
                       ("`No timeline holds it`", 'ADVICE="No timeline holds it')):
        assert said in second and code in script, said
    assert "cannot check a restore without a `--target-time`" in second and "`recovered_to` must be close" in second
    assert re.search(r"^\| `timeline \.\.\. does not hold the target time` \|", BACKUP_RUNBOOK, re.M)


def test_no_procedure_that_the_checklist_sends_to_starts_everything():
    """Their last step starts Caddy and the pager: with the erased accounts, the old passwords and the old on-call list."""
    followed = 0
    for number, point in _points().items():
        assert not re.search(r"secrets\.md`", point), f"point {number}: a link shows which section is meant"
        for path, anchor in re.findall(r"\]\(((?:\.\./)*[\w/.-]+\.md)#([\w-]+)\)", point):
            text = (REPO / "docs/runbooks" / path).resolve().read_text(encoding="utf-8")
            sections = {re.sub(r"[^\w -]", "", part.split("\n", 1)[0].lower()).replace(" ", "-"): part
                        for part in re.split(r"^#{2,4} ", text, flags=re.M)[1:]}
            if EVERYTHING.search(sections[anchor]):
                followed += 1
                flat = " ".join(point.split())
                assert re.search(r"\*\*[Ll]eave out its last step, `docker compose up -d --force-recreate --no-build`", flat), (number, anchor)
    assert followed   # "Rotate a secret" is one


def test_the_database_has_its_present_passwords_before_the_first_command_that_needs_one():
    """The restored roles have those of the restored time, and the comparison signs in as solace_app."""
    start = _bash_block(_points()[1], "ALTER ROLE")
    known = _bash_block(_raw_step(SECRETS_RUNBOOK, "Database passwords"), "ALTER ROLE")
    assert known.rstrip().endswith("docker compose up -d --force-recreate --no-build")
    assert start.replace("cd /opt/solace\n", "").strip() == known.rstrip().rsplit("\n", 1)[0].strip()
    assert "scripts.restore_list" not in _points()[1] and "scripts.restore_list" in _points()[2]


def test_a_second_restore_of_one_incident_keeps_the_first_list(tmp_path):
    """The restored database does not know what the first restore lost, and a list of it alone would be almost empty."""
    choose = _raw_step(BACKUP_RUNBOOK, "Choose the point")
    assert "another restore move the old one away" not in " ".join(choose.split())
    block = _bash_block(choose, "--also").replace("<TARGET_TIME>", "2026-12-25T09:30:00Z")
    (tmp_path / "etc").mkdir()
    path = tmp_path / "etc/restore-list.json"
    path.write_text("first", encoding="utf-8")
    failed = _as_operator(tmp_path, block, """case "$*" in *--also*) echo half; return 1;; esac""")
    assert path.read_text(encoding="utf-8") == "first", failed.stderr   # a run that failed loses nothing
    for expected in ("first+", "first++"):   # also at a third restore
        done = _as_operator(tmp_path, block, """case "$*" in *--also*) printf '%s+' "$(cat)";; esac""")
        assert path.read_text(encoding="utf-8") == expected, done.stderr
        assert path.stat().st_mode & 0o777 == 0o600
        time.sleep(1.1)   # the old ones are named by the second
    assert sorted(one.read_text(encoding="utf-8") for one in path.parent.iterdir()) == ["first", "first+", "first++"]
    _as_operator(tmp_path, _bash_block(_points()[11], "shred"), "true")
    assert list(path.parent.iterdir()) == []


def test_the_restored_time_is_compared_with_the_list():
    assert "--target-time <TARGET_TIME>" in _points()[2] and "begins_too_late" in _points()[2]


def test_a_restore_without_a_list_is_checked_as_well():
    points = _points()
    assert "scripts.restore_list --no-list" in points[2] and "--no-list" in points[8]
    assert "leave it out" not in " ".join(points[2].split())


def test_every_state_that_the_comparison_can_name_is_explained():
    code = (REPO / "scripts/restore_list.py").read_text(encoding="utf-8")
    text = _raw_step(BACKUP_RUNBOOK, "Before the services start again")
    for state in ("open_again", "lost", "closed_again", "lower_again", "granted_again", "waiting", "account_missing",
                  "not_in_the_list", "begins_too_late", "active_again", "no_primary_on_call"):
        assert state in code or state == "active_again"
        assert state in text, state
    for wants in ("primary", "backup", "off"):
        assert f"wants={wants}" in text, wants


def test_an_admin_whose_credentials_were_ended_gets_in_from_inside(tmp_path):
    """Caddy is down: without these calls the point stops at the enrollment token, while nobody is paged."""
    seen, res, log = _against_a_server(tmp_path, _bash_block(_points()[7], "/auth/mfa/verify"), _bash_block(_points()[7], "enroll/start"))
    assert res.returncode == 0, res.stderr
    assert [(method, path) for method, path, _, _ in seen[2:]] == [
        ("POST", "/api/v1/users/account-setup"), ("POST", "/api/v1/auth/login"),
        ("POST", "/api/v1/auth/mfa/enroll/start"), ("POST", "/api/v1/auth/mfa/enroll/confirm")]
    assert {token for _, _, token, _ in seen[4:]} == {"Bearer synthetic-token"} and seen[5][3] == {"code": "123456"}
    assert "synthetic" not in log and "123456" not in log and "Bearer" not in log


def test_the_checklist_after_a_restore_goes_in_the_order_that_leaves_nothing_old_alive():
    text = _raw_step(BACKUP_RUNBOOK, "Before the services start again")
    assert list(_points()) == list(range(1, 12))
    _in_order(text, "docker compose up -d --force-recreate --wait postgres", "ALTER ROLE", "scripts/db/crisis_events.sql",
              "scripts.restore_list --compare", "AUTH_PRIVATE_KEY_PEM", "grep -vxE 'caddy|notification-service'", "scripts.end_credentials", "/on-call",
              "scripts.erase_accounts", "up -d --force-recreate --no-build notification-service", "scripts.restore_list --compare",
              "/users/on-call-clinicians", "scripts.send_test_page", "up -d --force-recreate --no-build caddy", "Forgot password", "shred -u")
    # nothing starts Caddy before that, not even by itself
    started = [line for block in re.findall(r"```bash\n(.*?)```", text, re.S) for line in block.splitlines()
               if re.search(r"docker compose .*\bup\b", line)]
    assert [line for line in started if "caddy" not in line and not re.search(r"\b(postgres|notification-service)\b", line)] == []
    for name, service in yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"].items():
        assert not {"caddy", "notification-service"} & set(service.get("depends_on") or {}), name


def test_the_services_that_start_first_are_all_but_caddy_and_the_pager(tmp_path):
    block = _bash_block(_raw_step(BACKUP_RUNBOOK, "Before the services start again"), "grep -vxE").replace("<PRESENT_TAG>", "synthetic")
    log = tmp_path / "log"
    stub = tmp_path / "bin/docker"   # xargs runs a program, not a function
    stub.parent.mkdir()
    stub.write_text(f"#!/bin/sh\ncase \"$*\" in *--services*) printf 'caddy\\nuser-service\\nnotification-service\\npostgres\\n';;"
                    f" *) echo \"$*\" >> {log};; esac\n", encoding="utf-8")
    stub.chmod(0o755)
    res = _as_operator(tmp_path, f"export PATH={stub.parent}:$PATH; {block}", 'command docker "$@"')
    assert "compose up -d --force-recreate --no-build user-service postgres" in log.read_text(encoding="utf-8"), res.stderr


def _against_a_server(tmp_path, *blocks):
    """Blocks of the runbook against a server that writes down what it gets: that, the run, and the command lines."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            seen.append((self.command, self.path, self.headers.get("Authorization"), json.loads(body) if body else None))
            self.send_response(204)
            self.end_headers()

        do_GET = do_PUT = do_POST = _answer

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        script = "".join(blocks).replace("<USER_ID>", "u1").replace("<CLINICIAN_ID>", "c1").replace(
            "http://$IP:8001", f"http://$IP:{server.server_port}")
        script = re.sub(r"\bread -\w+ '[^']*' (\w+)", lambda m: f"{m[1]}='{TYPED[m[1]]}'", script)
        log = tmp_path / "argv"
        # the container of user-service has the address of the server; what curl gets is written down as well (WS-01.F6)
        script = f'curl() {{ echo "curl $*" >> {log}; command curl "$@"; }}\n' + script
        res = _as_operator(tmp_path, script, f'''echo "$*" >> {log}
case "$*" in "compose ps -q user-service") echo c0;; "inspect -f "*" c0") echo 127.0.0.1; echo 192.0.2.7;; *) return 1;; esac''')
    finally:
        server.shutdown()
        server.server_close()
    return seen, res, log.read_text(encoding="utf-8")


TYPED = {"LOGIN": '{"synthetic": "login"}', "FACTOR": '{"synthetic": "factor"}', "TOKEN": "synthetic-token",
         "SETUP": '{"synthetic": "setup"}', "CODE": "123456"}


def test_the_roster_is_corrected_through_the_routes_and_no_token_is_on_a_command_line(tmp_path):
    seen, res, log = _against_a_server(tmp_path, _bash_block(_points()[7], "/auth/mfa/verify"), _bash_block(_points()[7], "/admin/clinicians/"))
    assert res.returncode == 0, res.stderr
    assert [(method, path) for method, path, _, _ in seen] == [
        ("POST", "/api/v1/auth/login"), ("POST", "/api/v1/auth/mfa/verify"),
        *[("PUT", "/api/v1/admin/clinicians/u1/on-call")] * 3,
        ("POST", "/api/v1/admin/assignments"), ("GET", "/api/v1/users/on-call-clinicians")]
    assert [body for *_, body in seen[:2]] == [json.loads(TYPED["LOGIN"]), json.loads(TYPED["FACTOR"])]
    assert {token for _, _, token, _ in seen[2:]} == {"Bearer synthetic-token"}
    assert [body for *_, body in seen[2:5]] == [
        {"on_call": True, "backup": False}, {"on_call": True, "backup": True}, {"on_call": False, "backup": False}]
    assert seen[5][3] == {"clinician_id": "c1", "user_id": "u1"}
    assert "Bearer" not in log and "synthetic" not in log


@pytest.mark.parametrize("name", ["docs/runbooks/backup-restore.md", "docs/runbooks/deploy.md", "docs/runbooks/clinician-onboarding.md"])
def test_every_operator_command_of_the_runbooks_exists_with_its_flags(name):
    text = (REPO / name).read_text(encoding="utf-8").replace("\\\n", " ")
    text = re.sub(r" \|\| .*", "", text)   # what a line does when its command fails
    calls = re.findall(r"^ *(?!#)[^\n#]*\b(scripts\.[a-z_]+)((?: +[^\n|#]*)?)$", "\n".join(
        re.findall(r"^ *```bash\n(.*?)^ *```$", text, re.M | re.S)), re.M)
    assert calls
    for module, argv in calls:
        source = REPO / f"{module.replace('.', '/')}.py"
        assert source.is_file(), module
        code = source.read_text(encoding="utf-8")
        if "account_batch" in code:
            code += (REPO / "scripts/account_batch.py").read_text(encoding="utf-8")
        for flag in re.findall(r"(?<!\S)--[a-z-]+", argv):
            assert f'"{flag}"' in code, (module, flag)


def test_the_first_start_shows_the_waiting_crisis_events_of_every_service():
    section = _section(DEPLOY, "6.")
    query = next(line for line in section.splitlines() if "FROM event_outbox" in line)
    assert "source_service" in query and "source_service =" not in query, query


def test_with_a_known_password_the_new_password_comes_before_the_reset():
    """The reset takes the second factor off, and it alone kept somebody with the password out."""
    lost = _raw_step(ONBOARDING, "A lost second factor")
    first = " ".join(lost.split("**The command.**", 1)[0].split())
    assert re.search(r"somebody else (?:has|may have|knows)[^.]*password[^.]*\. .*\"Forgot password\".*before", first)
    after = " ".join(lost.split("**What the clinician does next,**", 1)[1].split())
    assert "Ask for that link **after** the reset, because" not in after
    assert "unusable" in lost and "It does not change the password." not in " ".join(lost.split())


# --- the limitations ----------------------------------------------------------------------------------------------


def test_limitations_do_not_promise_that_kafka_events_are_sent_again():
    """A row is PUBLISHED once the broker has it, and nothing ever sends such a row again."""
    text = _limitation("### 3.8")
    assert "Events in Kafka are sent again from the outbox" not in text
    assert re.search(r"had not reached Kafka[^.]*sent[^.]*\.", text) and "crisis_events.sql" in text
    assert "scripts.erase_accounts" in text
    assert re.search(r"consent[^.]*withdr[ae]wn?[^.]*granted again", text)


def test_a_rotation_during_a_restore_goes_back_to_the_checklist():
    """The line starts Caddy and the pager, and the checklist starts them last (WS-08.F4)."""
    rule = re.compile(r"[Dd]uring a restore, do not run this line; go back to the "
                      r"\[checklist of the backup runbook\]\(backup-restore\.md#before-the-services-start-again\)\.")
    passwords = _raw_step(SECRETS_RUNBOOK, "Database passwords")
    finish = SECRETS_RUNBOOK.split("\nFinish every rotation with", 1)[1].split("\n#", 1)[0]
    for name, text in (("passwords", passwords), ("finish", finish)):
        assert len(rule.findall(" ".join(text.split()))) == 1, name
    # beside the line that it is about: before the block that ends with it, and right behind it in the text
    assert rule.search(" ".join(passwords.split("```bash", 1)[0].split()))
    assert re.search(r"`docker compose up -d --force-recreate --no-build` with all of the stack's files \([^)]*\)\. During a restore,",
                     " ".join(finish.split()))
    assert "\n### Before the services start again\n" in BACKUP_RUNBOOK


def test_the_runbooks_say_that_the_google_links_go_with_the_credentials():
    """WS-08.F4: a Google account that somebody else linked opens the account without the password."""
    lost = " ".join(_raw_step(ONBOARDING, "A lost second factor").split())
    assert re.search(r"removes every link to a Google account[^.]*whatever the reason", lost)
    assert re.search(r"link[^.]*again[^.]*password", lost) and "stores: oauth_accounts=" in lost
    old = " ".join(_points()[6].split())
    assert "Google" in old and "`google_links`" in old and re.search(r"link[^.]*again[^.]*new password", old)


def test_the_runbook_says_when_the_google_links_stay_and_how_to_read_the_rows():
    lost = " ".join(_raw_step(ONBOARDING, "A lost second factor").split())
    [stays] = re.findall(r"\*\*One exception:\*\* an account without a second factor\.(.*?)The audit rows count", lost)
    assert "`lost_device`" in stays and "`nothing_to_do`" in stays and "links stay" in stays and "`compromised`: it removes them" in stays
    assert re.search(r"first, `partial` \| `oauth_accounts=<n>` \| So many links were there", lost)
    assert re.search(r"last, `error` \| `oauth_accounts`, no number \|[^|]*may be gone", lost)


def test_limitations_say_what_no_command_can_do_after_a_restore():
    text = _limitation("### 3.8")
    [rest] = re.findall(r"No command can[^:]*:(.*?)(?= - \*\*)", text)
    for needle in ("suspend", "care team", "withdrawn consent", "mail"):
        assert needle in rest, needle
    [vectors] = [part for part in re.split(r" - \*\*", text) if part.startswith("Weaviate may keep")]
    assert "newer than the restored time" in vectors and "WEAVIATE_ENABLED" in vectors
    assert "docker compose --profile vector rm -sf weaviate" in vectors and "`_weaviate_data`" in vectors and "docker volume rm" in vectors
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["weaviate"]["profiles"] == ["vector"] and "weaviate_data" in compose["volumes"]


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


# --- the order in which a running stack stops (WS-13.F9, W45-events-1) ---------------------------------------------

DEPLOY_RUNBOOK = (REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8")
STOP_SECTION = "Stop the services in order"
STOP_LINK = "deploy.md#stop-the-services-in-order"
RECREATE = "docker compose up -d --force-recreate"
# a shell with a small image that is here already (the autoheal service's)
DUMMY_IMAGE = "willfarrell/autoheal:1.2.0@sha256:31f580ef0279eaced5b38d631b08c474d70d8403c1c2fdd6ddcf2e879d5f3f7c"


def _sections(text):
    """``(title, text)`` of every part under a heading, also of a ``###`` one."""
    parts = re.split(r"^#{2,3} (.+)$", text, flags=re.M)
    return list(zip(parts[1::2], parts[2::2], strict=True))


def test_the_services_stop_before_a_running_stack_is_recreated():
    """`up --force-recreate` alone stops Postgres first: a crisis of that moment is held in memory only, and lost."""
    assert dict(_sections(DEPLOY_RUNBOOK)).keys() >= {STOP_SECTION}
    # a dev stack, where nobody is waiting for help
    other = {("secrets", "Dev: your own generated secrets (optional)"),
             ("secrets", "Clean the keys out of a working-tree `.env` (owner, once)")}
    seen = set()
    for name, text in (("deploy", DEPLOY_RUNBOOK), ("DEPLOY", DEPLOY), ("secrets", SECRETS_RUNBOOK), ("BRINGUP", BRINGUP)):
        for title, part in _sections(text):
            command = re.search(rf"^ *{RECREATE}|`{RECREATE}(?: --no-build)?`", part, re.M)
            if command is None or title == STOP_SECTION:
                continue
            seen.add((name, title))
            if (name, title) not in other:
                link = "(#stop-the-services-in-order)" if name == "deploy" else STOP_LINK
                assert link in part[:command.start()], (name, title)
    assert seen >= other | {("deploy", "Upgrade"), ("deploy", "Rollback"), ("DEPLOY", "6.5 Start"), ("secrets", "Change a secret on a running stack"),
                            ("secrets", "Rotate a secret"), ("secrets", "Rotate the audit key"), ("secrets", "Database passwords"),
                            ("BRINGUP", "3. Build + start the stack")}
    down = dict(_sections(DEPLOY_RUNBOOK))["Rollback"]
    assert down.index("(#stop-the-services-in-order)") < down.index("scripts.restore_list") < down.index("docker compose down") < down.index(RECREATE)
    for name in ("docker-compose.yml", "docker-compose.prod.yml"):       # the comments that show the command
        head, found, _ = (REPO / name).read_text(encoding="utf-8").partition(" up -d --force-recreate")
        assert found and "docs/runbooks/" + STOP_LINK in head, name


def test_the_runbook_says_that_the_other_start_commands_are_for_a_stack_that_does_not_run():
    """The page sends the operator to the bring-up document, whose section 3 starts a stack that nobody has stopped."""
    intro = " ".join(DEPLOY_RUNBOOK.split("\n## ", 1)[0].split())
    assert "](../STAGING-BRINGUP.md)" in intro
    said, = (sentence for sentence in re.split(r"(?<=\.) ", intro) if "section 3" in sentence)
    assert "section 3 of [STAGING-BRINGUP.md](../STAGING-BRINGUP.md)" in said and "`docker-compose.prod.yml`" in said
    assert "stack that does not run" in said
    assert "after a render too" in intro and "(#stop-the-services-in-order)" in intro.split(said, 1)[1]
    assert RECREATE in dict(_sections(BRINGUP))["3. Build + start the stack"]


def test_every_section_number_of_the_runbook_names_its_document():
    """This page has no numbered sections, and three of the documents that it names could be "that document"."""
    text, documents = " ".join(DEPLOY_RUNBOOK.split()), {"DEPLOY": DEPLOY, "STAGING-BRINGUP": BRINGUP}
    number = r"\d+(?:\.\d+)*"
    found = re.findall(rf"(?:(DEPLOY|STAGING-BRINGUP)\.md,? )?\bsections? ({number})(?: (?:to|and) ({number}))?"
                       r"(?: of \[(DEPLOY|STAGING-BRINGUP)\.md\])?", text)
    assert len(found) == len(re.findall(r"\bsections? \d", text)) > 5
    for before, first, last, after in found:
        assert before or after, f"section {first} of which document?"
        for wanted in filter(None, (first, last)):
            assert re.search(rf"^#{{2,3}} {re.escape(wanted)}\.? ", documents[before or after], re.M), (before or after, wanted)


def test_the_order_is_written_down_once():
    stops = [(name, line) for name, text in (("deploy", DEPLOY_RUNBOOK), ("DEPLOY", DEPLOY), ("secrets", SECRETS_RUNBOOK))
             for line in re.findall(r"^ *docker compose stop [a-z].*$", text, re.M)]
    assert stops and {name for name, _ in stops} == {"deploy"}
    # all nine of them, each once; notification-service takes the last crisis events of the others, and asks user-service whom
    # to page
    apps = [names for _, line in stops if set(names := line.split()[3:]) & set(APP_SERVICES)]
    assert sorted(sum(apps, [])) == sorted(APP_SERVICES)
    assert apps[-2:] == [["notification-service"], ["user-service"]]


def test_the_stop_section_says_what_a_line_of_loss_asks_for():
    text = dict(_sections(DEPLOY_RUNBOOK))[STOP_SECTION]
    flat = " ".join(text.split())
    assert re.search(r"on-call clinical lead[^.]*by phone", flat) and "`user_id`" in flat and "incident record" in flat
    assert "alerting.md#from-a-user-id-to-help" in text and "alerting.md#crisiseventpublishfailures" in text
    assert "137" in flat   # a service that was killed writes no such line
    # the search finds every line that the code writes for something that was lost at a stop
    pattern, = re.findall(r"grep -E '([^']+)'", text)
    for event in ("safety_crisis_record_lost", "therapy_crisis_publish_retry_abandoned", "chat_refused_messages_left_at_stop",
                  "diagnosis_unread_crises_lost", "orchestrator_crisis_watches_lost"):
        assert re.search(pattern, json.dumps({"event": event, "level": "critical"})), event
    assert not re.search(pattern, json.dumps({"event": "safety_service_stopped", "note": "nothing_lost_here"}))
    # and says what each kind needs
    for event in ("safety_crisis_record_lost", "_crisis_publish_retry_abandoned", "chat_refused_messages_left_at_stop",
                  "diagnosis_unread_crises_lost"):
        assert event in text, event


def _stop_blocks():
    return re.findall(r"^ *```bash\n(.*?)^ *```$", dict(_sections(DEPLOY_RUNBOOK))[STOP_SECTION], re.M | re.S)


LOST_LINE = 'safety-service-1  | {"event": "safety_crisis_record_lost", "user_id": "00000000-0000-4000-8000-00000000c0de"}'
OTHER_LINE = 'loki-1  | level=info msg="nothing of interest"'


@pytest.mark.parametrize("logs,shown,not_shown", [
    (f"echo '{OTHER_LINE}'", "no line about a loss", "COULD NOT BE READ"),
    (f"echo '{OTHER_LINE}'; echo '{LOST_LINE}'", LOST_LINE, "no line about a loss"),
    (f"echo '{LOST_LINE}' >&2", LOST_LINE, "no line about a loss"),               # what a container wrote to stderr
    ("echo 'Error response from daemon' >&2; return 1", "COULD NOT BE READ", "no line about a loss"),
    (f"echo '{OTHER_LINE}'; return 1", "COULD NOT BE READ", "no line about a loss"),   # it broke off half way
    (f"echo '{LOST_LINE}'; return 1", LOST_LINE, "no line about a loss"),
    (f"echo '{LOST_LINE}'; return 1", "COULD NOT BE READ", "no line about a loss"),
    (":", "COULD NOT BE READ", "no line about a loss"),                             # nothing at all is no answer either
], ids=["nothing-lost", "lost", "lost-on-stderr", "fails", "breaks-off", "breaks-off-after-the-line", "and-says-so", "empty"])
def test_the_check_says_that_nothing_was_lost_only_when_the_logs_were_read(logs, shown, not_shown):
    """The start deletes the logs, so an all-clear that nobody checked loses the user id for good."""
    block, = (block for block in _stop_blocks() if "logs --since" in block)
    fakes = 'cd() { :; }\nsleep() { :; }\ndocker() { if [ "$2" = logs ]; then ' + logs + "; fi; }\n"
    out = subprocess.run(["bash", "-c", fakes + block], env={"PATH": os.environ["PATH"]}, stdin=subprocess.DEVNULL,  # noqa: S603, S607
                         capture_output=True, text=True, timeout=60, check=False)
    assert shown in out.stdout and not_shown not in out.stdout, out.stdout + out.stderr
    assert "`THE LOGS COULD NOT BE READ`" in dict(_sections(DEPLOY_RUNBOOK))[STOP_SECTION]   # and what to do then


def test_the_stop_section_says_how_to_find_an_event_that_nobody_has_handled():
    flat = " ".join(dict(_sections(DEPLOY_RUNBOOK))[STOP_SECTION].split())
    assert "crisis-escalation.md#when-no-notification-container-runs" in flat
    assert "sent to Kafka" in flat and "not handled" in flat


class _Dummies:
    """The strict stack as compose sees it (names, dependencies, order), with a shell in every container."""

    def __init__(self, config, tmp_path):
        self.name, self.file = f"ws13f9-{secrets.token_hex(4)}", tmp_path / "dummies.json"
        self.services = config["services"]
        conditions = [d["condition"] for s in self.services.values() for d in (s.get("depends_on") or {}).values()]
        assert "service_healthy" in conditions   # so the graph is the real one
        once = {name for s in self.services.values() for name, d in (s.get("depends_on") or {}).items()
                if d["condition"] == "service_completed_successfully"}
        lost = json.dumps({"event": "safety_crisis_record_lost", "user_id": "00000000-0000-4000-8000-00000000c0de"})
        services = {}
        for name, service in self.services.items():
            says = f"echo '{lost}'; " if name == "safety-service" else ""
            services[name] = {
                "image": DUMMY_IMAGE, "network_mode": "none", "stop_grace_period": "20s",
                "entrypoint": ["/bin/sh", "-c", "exit 0" if name in once else
                               f"trap \"{says.replace(chr(34), chr(92) + chr(34))}sleep 1; exit 0\" TERM; while true; do sleep 0.2; done"],
                "healthcheck": {"test": ["CMD", "true"], "interval": "1s", "start_period": "0s"},
                "depends_on": service.get("depends_on") or {}}
        self.file.write_text(json.dumps({"name": self.name, "services": services}), encoding="utf-8")
        self.env = _scrubbed_env() | {"COMPOSE_FILE": str(self.file), "COMPOSE_PROJECT_NAME": self.name}

    def bash(self, script, check=True):
        # the runbook's directory does not exist here, and the project is this one's
        out = subprocess.run(["bash", "-c", "cd() { :; }\n" + script], env=self.env, cwd=self.file.parent,  # noqa: S603, S607
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600, check=False)
        assert not check or out.returncode == 0, out.stderr[-2000:]
        return out.stdout

    def stopped_during(self, script):
        """The services whose container ended while ``script`` ran, in that order, and what it printed."""
        # listened to from the start: the daemon remembers its last 256 events only, and every health check is one
        listener = ["docker", "events", "--filter", "event=die", "--filter",
                    f"label=com.docker.compose.project={self.name}", "--format",
                    '{{.TimeNano}} {{index .Actor.Attributes "com.docker.compose.service"}}']
        with subprocess.Popen(listener, env=self.env, stdout=subprocess.PIPE, text=True) as events:  # noqa: S603
            time.sleep(2)
            shown = self.bash(script)
            time.sleep(2)
            events.terminate()
            seen, _ = events.communicate(timeout=30)
        rows = sorted((int(at), name) for at, name in (line.split() for line in seen.splitlines()))
        return [name for _, name in rows], shown


@pytest.fixture
def dummies(render, tmp_path):
    stack = _Dummies(render("strict", fragments=("docker-compose.observability.yml", "docker-compose.backup.yml")).config, tmp_path)
    try:
        stack.bash("docker compose up -d --wait; docker compose ps --services | grep -qx caddy")
        yield stack
    finally:
        stack.bash("docker compose down -v --timeout 1", check=False)
        assert stack.bash(f"docker ps -aq --filter label=com.docker.compose.project={stack.name}") == ""


BACKENDS = {"postgres", "redis", "kafka", "loki", "alloy"}


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_documented_order_keeps_the_database_until_the_services_have_stopped(dummies):
    # what compose does by itself, and why the section exists: the database goes while every service still runs
    alone, _ = dummies.stopped_during(RECREATE)
    first_app = min(alone.index(name) for name in APP_SERVICES)
    assert {"postgres", "kafka", "alloy"} <= set(alone[:first_app]), alone

    stopped, shown = dummies.stopped_during("\n".join(_stop_blocks()))
    assert not BACKENDS & set(stopped), stopped            # they still run: the last lines were stored and shipped
    assert set(stopped) == {"autoheal", "caddy", *APP_SERVICES}, stopped
    assert stopped.index("autoheal") < stopped.index("caddy") < min(stopped.index(name) for name in APP_SERVICES)
    assert stopped.index("orchestrator-service") < stopped.index("safety-service")   # its last turns are still checked
    # nothing depends on it, so one command for all would stop it first, while the others still send crises to Kafka
    assert stopped[-2:] == ["notification-service", "user-service"], stopped
    # the check of the section shows the line, with the person in it
    assert "safety_crisis_record_lost" in shown and "00000000-0000-4000-8000-00000000c0de" in shown

    after, _ = dummies.stopped_during(RECREATE)
    assert BACKENDS <= set(after) and not {"caddy", *APP_SERVICES} & set(after), after
    states = dict(line.split() for line in dummies.bash("docker compose ps -a --format '{{.Service}} {{.State}}'").splitlines())
    assert {states[name] for name in ("caddy", "autoheal", *APP_SERVICES)} == {"running"}
