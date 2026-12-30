"""The shell for the encrypted file, and the mail login of Amazon SES (WS-03.F9; D-07, D-12).

Both use the tools image of deploy/sops/Dockerfile, without a network. Docker Desktop shows every file of Windows as readable for
everybody, which the key checks refuse, so the keys are copied into the memory of the container with mode 0400.

``smtp-credentials`` makes an access key of the user that may only send mail, derives the SMTP password from it
(https://docs.aws.amazon.com/ses/latest/dg/smtp-credentials.html) and pipes both into the encrypted file. Neither value reaches an
argument, the screen or a disk. A key that could not be stored is switched off at once, and the file is put back as it was.
"""
from __future__ import annotations

import base64
import contextlib
import csv
import hashlib
import hmac
import io
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Final

from deploy.aws.calls import MAIL_USER, REGION, AwsError, Stop, command
from deploy.aws.stacks import aws_command

if TYPE_CHECKING:
    from deploy.aws.calls import App, Clients

IMAGE: Final = "solace/sops-tools"
BUILD_FILE: Final = "deploy/sops/Dockerfile"
SECRETS: Final = "deploy/secrets"

#: in the container of `secrets-shell`; load_keys is run again after a new key was made
SHELL: Final = """
load_keys() {
  for file in /keys/*.agekey /keys/*.pem; do
    case "$file" in *.pub.pem) continue ;; esac
    if [ -f "$file" ]; then install -m 0400 "$file" "/run/solace/${file##*/}"; fi
  done
}
export -f load_keys
load_keys
exec bash
"""

_OPEN = """
install -m 0400 /keys/env.agekey /run/solace/env.agekey
export SOPS_AGE_KEY_FILE=/run/solace/env.agekey
"""
CAN_OPEN: Final = _OPEN + 'sops decrypt "/secrets/$1" >/dev/null\n'
#: reads the two values as JSON texts, one per line. printf is a builtin, so neither is ever an argument of a program. The file is
#: changed as a copy in memory (encrypted all the time) and goes back only when both values are in it.
STORE: Final = _OPEN + """
IFS= read -r user
IFS= read -r password
cp "/secrets/$1" /run/solace/new.sops.yaml
printf '%s' "$user" | sops set --value-stdin /run/solace/new.sops.yaml '["EMAIL_SMTP_USERNAME"]'
printf '%s' "$password" | sops set --value-stdin /run/solace/new.sops.yaml '["EMAIL_SMTP_PASSWORD"]'
cat /run/solace/new.sops.yaml > "/secrets/$1"
"""


def mount(source: PurePath, target: str, *, read_only: bool = False) -> str:
    """One ``--mount`` value. ``-v`` would split a Windows path at its drive letter; docker reads this one as a line of CSV."""
    line = io.StringIO()
    csv.writer(line, lineterminator="").writerow(["type=bind", f"src={source}", f"dst={target}", *(["readonly"] if read_only else [])])
    return line.getvalue()


def _build(app: App, docker: str) -> None:
    app.say("The tools image is being prepared. The first time this takes some minutes.")
    if app.run([docker, "build", "-f", str(app.root / BUILD_FILE), "-t", IMAGE, str(app.root)], capture=False).returncode:
        raise Stop("Docker could not make the tools image. Start Docker Desktop, wait until it says that it runs, and repeat the command")


def _who() -> list[str]:
    return [] if os.name == "nt" else [f"{os.getuid()}", f"{os.getgid()}"]


def memory(place: str) -> str:
    """One ``--tmpfs`` value: a directory in memory that only the user of the container can read."""
    return f"{place}:mode=0700" + (",uid={},gid={}".format(*_who()) if _who() else "")


def _container(docker: str, *options: str) -> list[str]:
    """No network, no image from the internet under this name, and a directory in memory that only its user can read."""
    owner = ["--user", ":".join(_who())] if _who() else []
    return [docker, "run", "--rm", "--pull", "never", "--network", "none", *owner, "--tmpfs", memory("/run/solace"), *options]


def _commit(environment: str) -> str:
    """The whole folder: the creation rule and the list of the custodians belong to the file. Git leaves out what is not encrypted."""
    return f'commit the file: git add {SECRETS}, then: git commit -m "Secrets of {environment}", and read the id of the commit in the first line of: git log -1'


def secrets_shell(app: App) -> int:
    docker = app.program("docker")
    environment = app.settings.need("environment")[0]
    keys = app.home / "solace-keys"
    if not keys.is_dir():
        keys.mkdir(mode=0o700)
        app.say(f"A new folder for the keys: {keys}. Its disk must be encrypted, and each key needs a second copy offline.")
    _build(app, docker)
    app.say(f"The shell opens now. Your files are in /src, and the folder {keys} is /keys. A copy of each key is in /run/solace, in memory, and "
            "SOPS_AGE_KEY_FILE names the one of the environment.")
    app.say("After a block that makes a new key, type: load_keys")
    app.say(f"When it was the first key of {environment}: load_keys && export SOPS_AGE_KEY_FILE=/run/solace/{environment}.agekey")
    app.say("What to do in it: docs/runbooks/secrets.md, \"On Windows\" first. Leave it with: exit")
    ended = app.run([*_container(docker, "-it", "--tmpfs", memory("/plain")), "--mount", mount(app.root, "/src"), "--mount", mount(keys, "/keys"),
                     "-e", f"SOPS_AGE_KEY_FILE=/run/solace/{environment}.agekey", IMAGE, "bash", "-euc", SHELL], capture=False)
    if ended.returncode:
        app.say(f"The shell ended with the code {ended.returncode}.")
    app.say(f"Next, when the encrypted file is new: {command('smtp-credentials')}")
    app.say(f"When it is complete, {_commit(environment)}, then: {command('preflight --for ship')}")
    return 0


# --------------------------------------------------------------------------- the mail login


def smtp_password(secret_access_key: str) -> str:
    """The documented steps of Amazon SES. The password works in this region only."""
    signature = ("AWS4" + secret_access_key).encode("utf-8")
    for part in ("11111111", REGION, "ses", "aws4_request", "SendRawEmail"):
        signature = hmac.new(signature, part.encode("utf-8"), hashlib.sha256).digest()
    return base64.b64encode(b"\x04" + signature).decode("ascii")


def smtp_credentials(app: App, *, apply: bool) -> int:
    environment = app.settings.need("environment", "admin_profile")[0]
    if not apply:
        app.show_calls("admin", [("iam", "list_access_keys"), ("iam", "create_access_key"), ("iam", "update_access_key")])
        app.say(f"The new login goes straight into {SECRETS}/{environment}.sops.yaml, encrypted. Nobody sees it. The last call switches the key "
                "off, and is made only when the login could not be stored.")
        app.say(f"Next: {command('smtp-credentials --apply')}")
        return 0
    docker = app.program("docker")
    target, key = app.root / SECRETS / f"{environment}.sops.yaml", app.home / "solace-keys" / f"{environment}.agekey"
    for path, what in ((target, "the encrypted file"), (key, "the key of the environment")):
        if not path.is_file():
            raise Stop(f"{what} is not there: {path}. Make it first: {command('secrets-shell')} (docs/runbooks/secrets.md). No key was made")
    aws = app.aws("admin", writes=True)
    present = aws.iam.list_access_keys(UserName=MAIL_USER)["AccessKeyMetadata"]
    if len(present) > 1:
        raise Stop(_two_keys(app, environment, present))
    _build(app, docker)

    def container(*options: str) -> list[str]:
        return [*_container(docker, "-i", *options), "--mount", mount(target.parent, "/secrets"),
                "--mount", mount(key, "/keys/env.agekey", read_only=True), IMAGE, "sh", "-euc"]

    # everything that can fail without a new key fails here
    if app.run([*container(), CAN_OPEN, "sh", target.name]).returncode:
        raise Stop(f"{target.name} cannot be opened with the key {key.name}. No key was made. Check in the shell that both belong together: "
                   f"{command('secrets-shell')}")
    before, name = target.read_bytes(), f"solace-smtp-{app.now():%Y%m%d%H%M%S}"
    made = aws.iam.create_access_key(UserName=MAIL_USER)["AccessKey"]
    key_id = made["AccessKeyId"]
    try:
        values = "".join(f"{json.dumps(value)}\n" for value in (key_id, smtp_password(made["SecretAccessKey"])))
        stored = app.run([*container("--name", name), STORE, "sh", target.name], data=values.encode("utf-8")).returncode == 0
    except BaseException:       # Ctrl-C too: a key that is stored nowhere must not stay good
        stored = False
    if not stored:
        key_now = _switch_off(app, aws, key_id)
        raise Stop(f"the new login could not be stored. {_put_back(app, docker, name, target, before)} {key_now}")
    app.say(f"The mail login is in {SECRETS}/{target.name}, encrypted. Nobody has seen it.")
    for row in present:
        if row["Status"] == "Active":
            app.say(f"The key {row['AccessKeyId']} of before still works. When the host sends mail with the new one, or there is no host yet, switch it off: "
                    + aws_command(app, "admin", f"iam update-access-key --user-name {MAIL_USER} --access-key-id {row['AccessKeyId']} --status Inactive"))
    app.say(f"Next: {_commit(environment)}, then: {command('preflight --for ship')}")
    return 0


def _two_keys(app: App, environment: str, present: Sequence[Mapping[str, Any]]) -> str:
    """AWS keeps two keys for a user at most. The one that goes must not be the one that the crisis mails need."""
    ids = ", ".join(f"{row['AccessKeyId']} ({row['Status']})" for row in present)
    said = f"the user {MAIL_USER} has two keys, and AWS allows no third: {ids}. Nothing was changed.\n"
    change = f"--user-name {MAIL_USER} --access-key-id"
    if off := [row["AccessKeyId"] for row in present if row["Status"] != "Active"]:
        delete = aws_command(app, "admin", f"iam delete-access-key {change} {off[0]}")
        if len(off) == len(present):
            return (f"{said}Both are switched off, so nothing can send with them. Delete one now and repeat the command:\n  {delete}\n"
                    "A host that is already running sends no crisis mail until it has the new login: commit the file, then:\n"
                    f"  {command('ship --rev COMMIT --apply')}\n"
                    "  COMMIT is the full id in the first line of: git log -1. When users are on the host, first make a base backup, and on the host "
                    "follow docs/runbooks/deploy.md, Upgrade")
        return (f"{said}{off[0]} is switched off, so nothing can send with it. When a host is already running, first see that its mails arrive. "
                f"When there is no host yet, there is nothing to wait for. Then delete it and repeat the command:\n  {delete}")
    return (f"{said}Never guess: without its key the host sends no crisis mail. When there is no host yet, neither key is in use: go to step 3 with "
            "one of them.\n"
            f"1. Which one is in use? It is the user name in the encrypted file. Type in {command('secrets-shell')}:\n"
            f"  sops decrypt --extract '[\"EMAIL_SMTP_USERNAME\"]' /src/{SECRETS}/{environment}.sops.yaml\n"
            "  When the file has changed since the last `ship`, the host still uses the other one. The AWS console can help too: IAM, Users, "
            f"{MAIL_USER}, Security credentials, \"Last used\" of each key.\n"
            "2. Switch the other one off. With --status Active you take that back:\n  "
            + aws_command(app, "admin", f"iam update-access-key {change} ID --status Inactive") + "\n"
            "3. Only when a test mail of the host still arrives, or when there is no host yet, delete it and repeat this command:\n  "
            + aws_command(app, "admin", f"iam delete-access-key {change} ID"))


def _put_back(app: App, docker: str, name: str, target: Path, before: bytes) -> str:
    """The container goes on without its client, so it is ended first. Then the file gets the bytes back that it had, still encrypted."""
    with contextlib.suppress(Stop, KeyboardInterrupt):
        app.run([docker, "rm", "--force", name], timeout=60)
    try:
        if target.read_bytes() != before:
            target.write_bytes(before)
        return f"{target.name} is as it was before."
    except OSError:
        return (f"{target.name} was changed, holds a login that does not work, and could not be put back. Do not commit it. Bring back the last "
                f"committed one: git restore {SECRETS}/{target.name} (what was changed in it since then has to be done again).")


def _switch_off(app: App, aws: Clients, key_id: str) -> str:
    """What became of the key, and what comes next."""
    try:
        aws.iam.update_access_key(UserName=MAIL_USER, AccessKeyId=key_id, Status="Inactive")
    except (AwsError, KeyboardInterrupt) as error:
        by_hand = aws_command(app, "admin", f"iam update-access-key --user-name {MAIL_USER} --access-key-id {key_id} --status Inactive")
        return f"The new key {key_id} could not be switched off ({type(error).__name__}): it is STILL ACTIVE. Switch it off now: {by_hand}"
    return "The new key was switched off. Repeat the command when Docker works"
