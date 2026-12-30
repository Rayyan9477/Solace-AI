"""The way onto the host: one commit with its settings file, and a session for a person (WS-03.F9; DEPLOY.md, sections 5 and 6).

The code goes as an archive of exactly one commit through ``artifacts/`` of the artifact bucket, and so does the settings file. The
host compares both checksums, which come with the command, before it replaces anything. No address and no setting is a parameter
of the command: AWS keeps those in its history.
"""
from __future__ import annotations

import hashlib
import json
import re
import signal
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from deploy import render_secrets
from deploy.aws.calls import DOCUMENT, REGION, SESSION_DOCUMENT, AwsError, Stop, command, one_line
from deploy.aws.stacks import host_outputs, remember_shipped
from deploy.env import scan_env_file
from scripts.test import release_gate

if TYPE_CHECKING:
    from deploy.aws.calls import App, Clients
    from deploy.aws.settings import Settings

NEEDS: Final = ("deployer_profile", "environment", "domain", "certificate_email", "web_origins", "crisis_mail_from", "fallback_oncall_email",
                "alert_mail_to", "alert_mail_from", "alert_relay", "encryption_key_id", "llm_for_real_users")
UNPACK_SECONDS: Final = 900


def relay_password_missing(app: App, path: Path) -> str:
    """What is wrong when the alert relay has a login name and the encrypted file no password for it, or nothing. SOPS leaves the names readable.
    Without this the first start would fail on the host, after the build."""
    if app.settings.text("alert_relay_user") and not re.search(r"^ALERTMANAGER_SMTP_PASSWORD:", path.read_text(encoding="utf-8"), re.M):
        return (f"{path.name} has no ALERTMANAGER_SMTP_PASSWORD, and alert_relay_user of your settings names a login. Type the password in "
                f"{command('secrets-shell')} (docs/runbooks/secrets.md, \"Create the file of an environment\")")
    return ""


def host_settings(settings: Settings, outputs: Mapping[str, str]) -> str:
    """The settings file of the host: the names of docs/STAGING-BRINGUP.md section 1, and the backups to S3. It holds no secret."""
    text, environment = settings.text, settings.text("environment")
    values = {
        "ENVIRONMENT": environment,
        "SOLACE_SECRETS_DIR": f"/run/secrets/{environment}",
        "DOMAIN": text("domain"),
        "CADDY_ADMIN_EMAIL": text("certificate_email"),
        "CORS_ALLOWED_ORIGINS": text("web_origins"),
        "USER_SERVICE_FRONTEND_URL": text("web_origins").split(",")[0],
        "EMAIL_SMTP_HOST": f"email-smtp.{REGION}.amazonaws.com",
        "EMAIL_SMTP_PORT": "587",
        "EMAIL_SMTP_TLS_MODE": "starttls",
        "EMAIL_FROM_EMAIL": text("crisis_mail_from"),
        "NOTIFICATION_FALLBACK_ONCALL_EMAIL": text("fallback_oncall_email"),
        "ALERTMANAGER_EMAIL_TO": text("alert_mail_to"),
        "ALERTMANAGER_EMAIL_FROM": text("alert_mail_from"),
        "ALERTMANAGER_SMTP_SMARTHOST": text("alert_relay"),
        "ALERTMANAGER_SMTP_USERNAME": text("alert_relay_user"),
        "BEDROCK_MODEL_ID": text("bedrock_model_id"),
        "BEDROCK_EFFORT": text("bedrock_effort"),
        "LLM_PHI_EGRESS_APPROVED": text("llm_for_real_users"),
        "BACKUP_TARGET_DIR": "/mnt/solace-backup/postgres",
        "ENCRYPTION_KEY_ID": text("encryption_key_id"),
        "BACKUP_S3_URI": f"s3://{outputs['BackupBucketName']}/postgres",
        "BACKUP_KMS_KEY_ID": outputs["BackupKmsKeyArn"],
        "BACKUP_RETENTION_DAYS": "33",      # never more: DEPLOY.md 6.1
    }
    return "".join(["# Written by python -m deploy.aws ship from the owner's settings. It holds no secret.\n",
                    *(f"{name}={value}\n" for name, value in values.items())])


def host_script(rev: str, bucket: str, archive_sha: str, settings_sha: str, environment: str) -> list[str]:
    """The shell lines for the host, as root. Nothing is replaced before both files are there and as they were sent."""
    checked = release_gate._checked
    checked(rev, r"[0-9a-f]{40}", "the commit id")
    checked(bucket, r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", "the bucket name")
    for value in (archive_sha, settings_sha):
        checked(value, r"[0-9a-f]{64}", "the checksum")
    checked(environment, "|".join(release_gate.GATE_ENVIRONMENTS), "the environment")
    archive, sent, kept = f"/tmp/{rev}.zip", f"/tmp/{rev}-{settings_sha}.env", f"/tmp/{rev}.kept"  # noqa: S108 - on the host, by checksum
    target = f"/etc/solace/{environment}.env"
    fetch = [line for path, sha in ((archive, archive_sha), (sent, settings_sha)) for line in (
        f"aws s3 cp s3://{bucket}/artifacts/{path.rpartition('/')[2]} {path} --region {REGION} --only-show-errors",
        f"echo '{sha}  {path}' | sha256sum -c -")]
    return [
        "set -eu",
        "test -f /opt/solace-staging-ready || { echo 'STOP: the host is not ready, /opt/solace-staging-ready is missing' >&2; exit 3; }",
        f"trap 'rm -f {archive} {sent} {kept}' EXIT",
        *fetch,
        "rm -rf /opt/solace.new",
        f"unzip -q {archive} -d /opt/solace.new",
        "install -d -m 0700 /etc/solace",
        # a line that the operator added on the host stays; only its name is printed
        f": > {kept}",
        f"if [ -e {target} ]; then awk '{{ name = $0; sub(/=.*/, \"\", name) }} NR == FNR {{ sent[name]; next }} "
        f"/^[A-Za-z_][A-Za-z0-9_]*=/ && !(name in sent)' {sent} {target} > {kept}; fi",
        f"sed 's/=.*//; s/^/kept from the old settings file: /' {kept}",
        f"cat {kept} >> {sent}",
        "if [ -e /opt/solace ]; then rm -rf /opt/solace.old; mv /opt/solace /opt/solace.old; fi",
        "mv /opt/solace.new /opt/solace",
        f"install -m 0600 {sent} {target}",
        "echo 'The code is in /opt/solace.'",
    ]


def _git(app: App, git: str, otherwise: str, *arguments: str) -> str:
    """One question to git. ``otherwise`` is what it means when git has no answer, and what comes next."""
    done = app.run([git, "-C", str(app.root), *arguments])
    if done.returncode:
        raise Stop(f"{otherwise}. Nothing was sent")
    return done.stdout.decode("utf-8", "replace").strip()


def ship(app: App, *, rev: str, apply: bool) -> int:
    try:
        release_gate._rev(rev)
    except ValueError:
        raise Stop("--rev wants the full id of a commit, 40 characters. It is the first line of: git log -1") from None
    environment = app.settings.need(*NEEDS)[1]
    git = app.program("git")
    if (kind := _git(app, git, "this repository has no commit with that id. Compare it with the first line of: git log -1", "cat-file", "-t", rev)) != "commit":
        raise Stop(f"--rev must name a commit, and that is a {one_line(kind)}. Nothing was sent")
    secrets = f"deploy/secrets/{environment}.sops.yaml"
    app.say(f"The encrypted file {secrets}:")
    if render_secrets.main(["--check", "--env", environment, "--sops-file", str(app.root / secrets)]) != 0:
        raise Stop(f"the encrypted file is not ready; the lines above say why. Nothing was sent. Mend it: {command('secrets-shell')} (X-07)")
    if missing := relay_password_missing(app, app.root / secrets):
        raise Stop(f"{missing}. Nothing was sent")
    committed = _git(app, git, f"that commit does not hold the encrypted file {secrets}. Commit the file and ship that commit",
                     "rev-parse", f"{rev}:{secrets}")
    if committed != _git(app, git, f"git cannot read {secrets} on this computer. Repeat the command", "hash-object", str(app.root / secrets)):
        raise Stop(f"{secrets} of that commit is not the one that was just checked. The commit is older than the last change of a secret and "
                   "could bring back values that were withdrawn. Commit the file and ship that commit. Nothing was sent")
    if not app.settings.text("bedrock_model_id"):
        app.say("bedrock_model_id is empty: the product answers without a language model (X-08).")
    if not apply:
        app.show_calls("deployer", [("cfn", "describe_stacks"), ("s3", "put_object"), ("ssm", "send_command")],
                       along=[("ssm", "describe_instance_information"), ("ssm", "get_command_invocation")])
        app.say(f"Next: {command(f'ship --rev {rev} --apply')}. When users are on the host, first make a base backup (docs/runbooks/deploy.md, Upgrade)")
        return 0
    return _send(app, rev, environment, git)


def _send(app: App, rev: str, environment: str, git: str) -> int:
    aws = app.aws("deployer", writes=True)
    outputs = host_outputs(app, aws, "InstanceId", "ArtifactBucketName", "BackupBucketName", "BackupKmsKeyArn")
    instance, bucket = outputs["InstanceId"], outputs["ArtifactBucketName"]
    if (ping := ping_of(aws, instance)) != "Online":
        raise Stop(f"the host does not answer to AWS ({ping}). Nothing was sent. See what is wrong: {command('status')}")
    app.folder.mkdir(parents=True, exist_ok=True)
    settings = app.folder / f"{rev}-{environment}.env"
    settings.write_bytes(host_settings(app.settings, outputs).encode("utf-8"))      # bytes: Windows would write CRLF
    if scan_env_file.main([str(settings)]) != 0:
        raise Stop("the settings file of the host is not in order; the lines above name what to correct in your settings. Nothing was sent")
    archive = app.folder / f"{rev}.zip"
    packed = release_gate.archive_command(rev, out=app.folder)
    if app.run([git, "-C", str(app.root), *packed[3:]]).returncode or not archive.is_file():
        raise Stop("git could not pack the commit. Nothing was sent")
    sums = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (archive, settings)]
    for path, name in ((archive, f"{rev}.zip"), (settings, f"{rev}-{sums[1]}.env")):
        with path.open("rb") as body:
            aws.s3.put_object(Bucket=bucket, Key=f"artifacts/{name}", Body=body)
        app.say(f"Uploaded: {name}")
    sent = aws.ssm.send_command(DocumentName=DOCUMENT, InstanceIds=[instance], Parameters={
        "commands": host_script(rev, bucket, *sums, environment), "executionTimeout": [str(UNPACK_SECONDS)]})["Command"]["CommandId"]
    app.say("The host unpacks. This takes a minute or two.")
    status = release_gate._wait(aws, sent, instance, timeout_s=UNPACK_SECONDS + 300, sleep=app.sleep)      # type: ignore[arg-type]
    answer = _output(aws, sent, instance)
    for line in answer.splitlines()[-12:]:
        app.say(f"  {line}")
    if status != "Success":
        app.say(f"FAILED: the host answered {status}. When the last lines above name a checksum, repeat the command; the release of before is in "
                "place as long as \"The code is in /opt/solace.\" is not among them.")
        return 1
    remember_shipped(app, rev)
    app.say(f"Done: the host has the commit {rev} and the settings of {environment}.")
    app.say(f"Next: open a session ({command('session')}), there `sudo -i`, then: bash /opt/solace/deploy/host/solace-host.sh unlock")
    app.say("When the product runs on the host already, go on with step 3 of \"Upgrade\" in docs/runbooks/deploy.md instead.")
    return 0


def _output(aws: Clients, sent: str, instance: str) -> str:
    try:
        row = aws.ssm.get_command_invocation(CommandId=sent, InstanceId=instance)
    except AwsError as error:
        return f"the output of the host cannot be read: {error}"
    return f"{row.get('StandardOutputContent', '')}\n{row.get('StandardErrorContent', '')}".strip()


def ping_of(aws: Clients, instance: str) -> str:
    found = aws.ssm.describe_instance_information(Filters=[{"Key": "InstanceIds", "Values": [instance]}])["InstanceInformationList"]
    return str(found[0].get("PingStatus", "unknown")) if found else "not connected to Session Manager"


# --------------------------------------------------------------------------- the session


def recording(aws: Clients) -> str | None:
    """Why a session would leave a copy of what is typed in it, or None. The age key is pasted there."""
    try:
        content = aws.ssm.get_document(Name=SESSION_DOCUMENT, DocumentFormat="JSON")["Content"]
    except AwsError as error:
        if error.code == "InvalidDocument":     # nobody has set preferences, so nothing is recorded
            return None
        raise
    try:
        inputs: Any = json.loads(content)["inputs"]
        # https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-schema.html
        places = [name for name in ("s3BucketName", "cloudWatchLogGroupName") if inputs.get(name)]
    except (ValueError, KeyError, TypeError, AttributeError):
        return "the preferences of Session Manager cannot be read, so a log of the session cannot be ruled out"
    return f"Session Manager writes every session into a log ({', '.join(places)})" if places else None


def session(app: App) -> int:
    cli = app.program("aws")
    app.program("session-manager-plugin")
    aws = app.aws("deployer")
    instance = host_outputs(app, aws, "InstanceId")["InstanceId"]
    if why := recording(aws):
        raise Stop(f"{why}. The key of the environment would end up in that log. No session was opened. Switch the log off: AWS console, Systems "
                   "Manager, Session Manager, Preferences (S3 logging and CloudWatch logging)")
    aws.cli.allow("start_session", Target=instance)
    app.say(f"The session on {instance} opens now. First type: sudo -i")
    app.say("To start the product on a new host, or after the host has started again: bash /opt/solace/deploy/host/solace-host.sh unlock, then the same "
            "with first-start, and a few minutes later with check")
    app.say("Leave it with: exit (twice)")
    # Ctrl-C belongs to the command on the host. A function, because a program would inherit SIG_IGN and never get it.
    before = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        ended = app.run([cli, "ssm", "start-session", "--target", instance, "--profile", aws.profile, "--region", REGION], capture=False)
    finally:
        signal.signal(signal.SIGINT, before)
    if ended.returncode:
        app.say(f"The session ended with the code {ended.returncode}. When it never opened, look at the host: {command('status')}")
        return 1
    return 0
