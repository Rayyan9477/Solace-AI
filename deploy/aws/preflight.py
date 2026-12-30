"""What is ready and what is missing for a step, and how the host is (WS-03.F9).

One line per point: ``ready``, ``missing`` or ``not checked``, what to do, the open item (X-nn) and the section of
docs/release/PRR.md that the point helps to prove. Nothing is changed and no box is ticked: a person does that with the evidence.
What cannot be seen from here is ``not checked`` with the reason, never ``ready``.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from deploy import render_secrets
from deploy.aws import ship, stacks
from deploy.aws.calls import HOST_STACK, PROGRAMS, WATCH_STACK, AwsError, Stop, command, one_line
from deploy.aws.settings import Empty
from scripts.test import release_gate

if TYPE_CHECKING:
    from deploy.aws.calls import App, Clients

READY, MISSING, UNKNOWN = "ready", "missing", "not checked"
CUSTODIANS: Final = 2
VPC: Final = "vpc-07664ce966d106387"        # the default network of the account, and the default of the template
#: Caddy serves the domain itself and these names under it (Caddyfile)
HOST_NAMES: Final = ("api", "auth", "grafana", "jaeger")
_WATCH = f"{WATCH_STACK}-"
ALERTS, BUILD, GATE, ON_CALL, SECRETS = ("Alert routing", "Build, CI and deploy checks", "Gate runs", "On-call coverage",
                                        "Secrets rotation")


class Point(NamedTuple):
    state: str
    text: str
    item: str = ""
    box: str = ""

    def __str__(self) -> str:
        proves = ", ".join(part for part in (self.item, f'PRR.md "{self.box}"' if self.box else "") if part)
        return f"{self.state}: {self.text}{f' ({proves})' if proves else ''}"


# --------------------------------------------------------------------------- this computer


def _program(name: str, arguments: Sequence[str], good: str, bad: str) -> Callable[[App], list[Point]]:
    def look(app: App) -> list[Point]:
        title, what_for, link = PROGRAMS[name]
        found = app.which(name)
        if not found:
            return [Point(MISSING, f"{title}, needed to {what_for}. Install it from {link}")]
        if arguments:
            done = app.run([found, *arguments], timeout=60)
            if done.returncode or not re.search(good, (done.stdout or b"").decode("utf-8", "replace")):
                return [Point(MISSING, f"{title}: {bad}")]
        return [Point(READY, title)]
    look.__name__ = name
    return look


aws_cli = _program("aws", ["--version"], r"aws-cli/2\.", f"another version is installed. Install version 2 from {PROGRAMS['aws'].link}")
plugin = _program("session-manager-plugin", [], "", "")
docker = _program("docker", ["info", "--format", "{{.ServerVersion}}"], "", "it does not run. Start Docker Desktop and wait until it says that it runs")
git = _program("git", [], "", "")


def _settings_for(names: Sequence[str]) -> Callable[[App], list[Point]]:
    def look(app: App) -> list[Point]:
        try:
            app.settings.need(*names)
        except Empty as empty:
            return [Point(MISSING, empty.short)]
        return [Point(READY, "the settings for this step")]
    look.__name__ = "settings"
    return look


# --------------------------------------------------------------------------- the account


def admin_sign_in(app: App) -> list[Point]:
    app.aws("admin")
    return [Point(READY, "the admin profile, in the right account", "X-01")]


def deployer_sign_in(app: App) -> list[Point]:
    app.aws("deployer")
    return [Point(READY, "the deployer profile, in the right account", "X-01")]


def grant(app: App) -> list[Point]:
    problems = stacks.grant_problems(app.aws("deployer"))
    if problems:
        return [Point(MISSING, f"the grant differs from the plan in {len(problems)} rights, first: {problems[0]}. See all: {command('check-grant')}", "X-01")]
    return [Point(READY, "the grant of the deployer", "X-01")]


def subnet(app: App) -> list[Point]:
    wanted = app.settings.need("subnet_id")[0]
    aws = app.aws("deployer")
    (row, *_) = aws.ec2.describe_subnets(SubnetIds=[wanted])["Subnets"] or [{}]
    if row.get("VpcId") != VPC:
        return [Point(MISSING, "subnet_id is not in the default VPC of the account. Choose another one in the AWS console, VPC, Subnets")]
    if not row.get("MapPublicIpOnLaunch"):
        return [Point(MISSING, "subnet_id is not public. Choose one with \"Auto-assign public IPv4 address: Yes\"")]
    return [Point(READY, "a public subnet of the default VPC")]


def model(app: App) -> list[Point]:
    chosen, arns = app.settings.text("bedrock_model_id"), set(app.settings["bedrock_model_arns"])
    if not chosen or not arns:
        return [Point(MISSING, f"no language model is chosen; the product then answers without one. See what there is: {command('models')}", "X-08", BUILD)]
    models, profiles = stacks.offered(app.aws("deployer"))
    if chosen in profiles:
        needed = {profiles[chosen]["inferenceProfileArn"], *(row["modelArn"] for row in profiles[chosen]["models"])}
        active = profiles[chosen].get("status") == "ACTIVE"
    elif chosen in models:
        needed, active = {models[chosen]["modelArn"]}, models[chosen].get("modelLifecycle", {}).get("status") == "ACTIVE"
    else:
        return [Point(MISSING, f"the account does not offer {chosen}. See what there is: {command('models')}", "X-08", BUILD)]
    if not active:
        return [Point(MISSING, f"{chosen} is not active any more. Choose another one: {command('models')}", "X-08", BUILD)]
    if arns != needed:
        return [Point(MISSING, f"bedrock_model_arns does not fit {chosen}. Take the lines of: {command(f'models --profile-id {chosen}')}", "X-08", BUILD)]
    return [Point(READY, f"the language model {chosen} is offered. Whether it answers shows only: {command(f'models --try {chosen} --apply')}", "X-08", BUILD)]


def mail_service(app: App) -> list[Point]:
    """The sending domain and the sandbox of Amazon SES."""
    domain = app.settings.need("domain")[0]
    aws = app.aws("deployer")
    try:
        row = aws.ses.get_email_identity(EmailIdentity=domain)
        dkim = row.get("DkimAttributes", {}).get("Status", "unknown")
        verified = bool(row.get("VerifiedForSendingStatus")) and dkim == "SUCCESS"
        identity = Point(READY, f"Amazon SES may send for {domain}", "X-03", ALERTS) if verified else Point(
            MISSING, f"Amazon SES may not send for {domain} yet (DKIM: {dkim}). Compare the DKIM records in the DNS; it can take up to 72 hours", "X-03", ALERTS)
    except AwsError as error:
        if error.code != "NotFoundException":
            raise
        identity = Point(MISSING, f"Amazon SES does not know {domain}. Make the mail stack: {command('stack mail')}", "X-03", ALERTS)
    account = aws.ses.get_account()
    if account.get("ProductionAccessEnabled") and account.get("SendingEnabled"):
        return [identity, Point(READY, "Amazon SES sends to every mailbox", "X-03", ALERTS)]
    if account.get("ProductionAccessEnabled"):
        return [identity, Point(MISSING, "AWS has switched sending off for the account. Look at the Account dashboard of Amazon SES", "X-03", ALERTS)]
    return [identity, Point(MISSING, "Amazon SES is still in the sandbox: only verified mailboxes get mail. Ask for production access in the AWS "
                            "console, Amazon SES, Account dashboard", "X-03", ALERTS)]


# --------------------------------------------------------------------------- the host


def host(app: App) -> list[Point]:
    aws = app.aws("deployer")
    instance = stacks.host_outputs(app, aws, "InstanceId")["InstanceId"]
    ping = ship.ping_of(aws, instance)
    if ping == "Online":
        return [Point(READY, f"the host {instance} answers to AWS", "X-01")]
    return [Point(MISSING, f"the host {instance} does not answer to AWS ({ping}). When it was just started, wait 10 minutes. Otherwise look at it in the "
                  "AWS console, EC2, Instances", "X-01")]


def _confirmed(aws: Clients, topic: str, title: str, nobody: str) -> list[Point]:
    rows = [row for page in aws.sns.get_paginator("list_subscriptions_by_topic").paginate(TopicArn=topic) for row in page["Subscriptions"]]
    waiting = [row for row in rows if not row.get("SubscriptionArn", "").startswith("arn:")]
    if not rows or waiting:
        return [Point(MISSING, f"{title} is not confirmed, so {nobody}. Open the mail from AWS in the on-call mailbox "
                      "and choose \"Confirm subscription\". The link works for about two days", box=ALERTS)]
    return [Point(READY, f"{title} is confirmed", box=ALERTS)]


def alarm_mail(app: App) -> list[Point]:
    aws = app.aws("deployer")
    return _confirmed(aws, stacks.host_outputs(app, aws, "AlarmTopicArn")["AlarmTopicArn"], "the mail of the host alarms", "no alarm of the host reaches anybody")


def watch_mail(app: App) -> list[Point]:
    """The watcher has a topic of its own, so AWS sends a second mail for it."""
    aws = app.aws("deployer")
    topic = stacks.outputs(stacks.find(aws, WATCH_STACK)).get("WatchTopicArn")
    if not topic:
        return [Point(MISSING, f"the stack {WATCH_STACK} is not made, so nothing outside the host notices when its alerts stop, and nobody watches "
                      f"the costs. Make it: {command('stack watch --plan')}", box=ALERTS)]
    return _confirmed(aws, topic, "the mail of the watcher, the second one from AWS,", "nobody hears when the alerts of the host stop")


class Alarm(NamedTuple):
    state: str
    mails: bool


def _states(aws: Clients) -> dict[str, Alarm]:
    pages = aws.cloudwatch.get_paginator("describe_alarms").paginate(AlarmNamePrefix=f"{HOST_STACK}-")
    return {row["AlarmName"]: Alarm(row["StateValue"], row.get("ActionsEnabled") is not False) for page in pages for row in page.get("MetricAlarms", [])}


def _judged(app: App, states: dict[str, Alarm], title: str, none: str, bad: str) -> list[Point]:
    if not states:
        return [Point(MISSING, f"{title}: there are none. {none}", box=ALERTS)]
    found = []
    if not_well := [f"{name} is {alarm.state}" for name, alarm in sorted(states.items()) if alarm.state != "OK"]:
        found.append(Point(MISSING, f"{title}: {', '.join(not_well)}. {bad}", box=ALERTS))
    if silent := sorted(name for name, alarm in states.items() if not alarm.mails):     # after a planned stop somebody forgets it
        found.append(Point(MISSING, f"{title}: the mails of {len(silent)} are switched off, so nobody hears of them. When they say OK, switch them on again "
                           f"(DEPLOY.md, section 3.1): {stacks.aws_command(app, 'admin', f'cloudwatch enable-alarm-actions --alarm-names {chr(32).join(silent)}')}",
                           box=ALERTS))
    return found or [Point(READY, f"{title}: all {len(states)} are OK", box=ALERTS)]


def _split(app: App) -> tuple[dict[str, Alarm], dict[str, Alarm]]:
    """The alarms of the host, and those of the watcher."""
    if "alarms" not in app.memo:
        app.memo["alarms"] = _states(app.aws("deployer"))
    states: dict[str, Alarm] = app.memo["alarms"]
    return {n: s for n, s in states.items() if not n.startswith(_WATCH)}, {n: s for n, s in states.items() if n.startswith(_WATCH)}


def _of_host(app: App, states: dict[str, Alarm]) -> list[Point]:
    return _judged(app, states, "the alarms of the host", f"Make the host: {command('stack host --plan')}",
                   "A new host needs about 15 minutes. An alarm that never leaves this state sends no further mail (DEPLOY.md, section 4)")


def _of_watch(app: App, states: dict[str, Alarm]) -> list[Point]:
    return _judged(app, states, "the alarms of the stack watch",
                   f"Nothing outside the host notices when its alerts stop. Make them: {command('stack watch --plan')}",
                   "Before the first start of the product that is expected: no heartbeat comes yet. After it they need about 15 minutes; when they stay so, "
                   "look into docs/runbooks/alerting.md")


def host_alarms(app: App) -> list[Point]:
    return _of_host(app, _split(app)[0])


def watch_alarms(app: App) -> list[Point]:
    return _of_watch(app, _split(app)[1])


def all_alarms(app: App) -> list[Point]:
    of_host, of_watch = _split(app)
    return [*_of_host(app, of_host), *_of_watch(app, of_watch)]


GATE_COMMAND: Final = ".\\scripts\\test\\release_gate.ps1 -Rev COMMIT -Environment production"


def gate(app: App) -> list[Point]:
    """The preflight of the release gate itself, so that both can never differ."""
    try:
        release_gate._preflight(app.aws("deployer"), HOST_STACK)      # type: ignore[arg-type]
    except release_gate._Stop as stop:
        return [Point(MISSING, f"the release gate would stop: {stop}. See the rights: {command('check-grant')}, and the host: {command('status')}", "X-01", GATE)]
    profile = app.settings.text("deployer_profile")
    named = "" if profile == release_gate.GATE_PROFILE else f' -AwsProfile "{profile}"'
    return [Point(READY, f"the release gate can start, when the product does not run on the host. In PowerShell: {GATE_COMMAND}{named} (COMMIT is "
                  "the full id in the first line of: git log -1). When it says that running "
                  "scripts is disabled, first type: Set-ExecutionPolicy -Scope Process Bypass. The computer must not sleep until it ends, which can take "
                  f"up to {release_gate.TIMEOUT_HOURS} hours", "X-01", GATE)]


def dns(app: App) -> list[Point]:
    domain = app.settings.need("domain")[0]
    address = stacks.host_outputs(app, app.aws("deployer"), "PublicIp")["PublicIp"]
    wrong = []
    for name in (domain, *(f"{part}.{domain}" for part in HOST_NAMES)):
        try:
            found = list(app.resolve(name))
        except (OSError, LookupError, UnicodeError):
            found = []
        if found != [address]:
            wrong.append(f"{name} ({', '.join(found) or 'no address'})")
    if wrong:
        return [Point(MISSING, f"these names do not point to the host {address}: {'; '.join(wrong)}. Correct the A records; a change can take an hour")]
    return [Point(READY, f"the domain and its names point to the host {address}")]


def session_log(app: App) -> list[Point]:
    app.program("aws")
    why = ship.recording(app.aws("deployer"))
    return [Point(MISSING, f"{why}. The key would end up there; switch the log off before a session", "X-07") if why
            else Point(READY, "no log of a session is kept", "X-07")]


# --------------------------------------------------------------------------- the encrypted file


def custodians(app: App) -> list[Point]:
    path = app.root / "deploy/secrets" / render_secrets.ESCROW_LIST
    try:
        found = len(render_secrets.read_escrow_recipients(path))
    except ValueError:
        found = 0
    if found < CUSTODIANS:
        return [Point(MISSING, f"{found} of {CUSTODIANS} public age keys in escrow-recipients.txt. Each custodian makes a key of their own "
                      f"(docs/runbooks/secrets.md, Escrow, in {command('secrets-shell')})", "X-07", SECRETS)]
    return [Point(READY, f"{found} public age keys in escrow-recipients.txt. That their owners can still use them shows only a test of each", "X-07", SECRETS)]


def encrypted_file(app: App) -> list[Point]:
    environment = app.settings.need("environment")[0]
    path = app.root / "deploy/secrets" / f"{environment}.sops.yaml"
    if not path.is_file():
        return [Point(MISSING, f"the encrypted file {path.name} is not made yet. Make it: {command('secrets-shell')}", "X-07", SECRETS)]
    said = io.StringIO()        # the check itself, with its lines kept: names only
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        code = render_secrets.main(["--check", "--env", environment, "--sops-file", str(path)])
    if code:
        lines = [line.removeprefix("render_secrets: ") for line in said.getvalue().splitlines() if "problems" not in line]
        return [Point(MISSING, f"the encrypted file {path.name} has {len(lines)} problems, first: {one_line(lines[0]) if lines else 'unknown'}", "X-07", SECRETS)]
    if missing := ship.relay_password_missing(app, path):
        return [Point(MISSING, missing, "X-07", SECRETS)]
    return [Point(READY, f"the encrypted file {path.name} is complete and for the right keys", "X-07", SECRETS)]


# --------------------------------------------------------------------------- before real users


def gate_result(app: App) -> list[Point]:
    """A result of the gate on this computer that the gate itself would count, for production."""
    good = []
    for path in sorted(app.folder.glob("*/*/summary.json")):
        rev = path.parent.parent.name
        with contextlib.suppress(OSError, ValueError):
            if release_gate._green(json.loads(path.read_text(encoding="utf-8")), rev, "production"):
                good.append(rev)
    if not good:
        return [Point(MISSING, f"no passed release gate for production under {app.folder}. Run it: {GATE_COMMAND}", "X-01", GATE)]
    return [Point(READY, f"the release gate passed for {', '.join(dict.fromkeys(good))}; compare it with the commit that goes live", "X-01", GATE)]


def people(app: App) -> list[Point]:
    """What no program can see."""
    why = "because only people can say it"
    return [
        Point(UNKNOWN, f"two on-call clinicians and the fallback mailbox, {why}", "X-05", ON_CALL),
        Point(UNKNOWN, f"the legal review, {why}", "X-06", "BAAs"),
        Point(UNKNOWN, f"the list of the pilot cohort, {why}", box="Who is admitted"),
        Point(UNKNOWN, "a restore from the bucket, because its report is on the host (solace-host.sh drill)", box="Restore-drill evidence"),
        Point(UNKNOWN, "a rotated secret and a rehearsed rollback, because the tool does not see what was done on the host", "X-07", "Rollback steps"),
        Point(UNKNOWN, "a test alert that arrived, because only its mailbox shows it", "X-03", ALERTS),
    ]


# --------------------------------------------------------------------------- the commands

STAGES: Final[dict[str, tuple[Callable[[Any], list[Point]], ...]]] = {
    "grant": (_settings_for(stacks.STACKS["grant"].needs), admin_sign_in),
    "mail": (_settings_for(stacks.STACKS["mail"].needs), admin_sign_in),
    "host": (_settings_for(stacks.STACKS["host"].needs), deployer_sign_in, grant, subnet, model),
    "gate": (git, deployer_sign_in, host, alarm_mail, watch_mail, host_alarms, gate),
    "ship": (git, docker, _settings_for(ship.NEEDS), custodians, encrypted_file, host),
    # without the alarms of the watcher: they wait for the first heartbeat, which comes with the first start
    "start": (aws_cli, plugin, session_log, host, dns, alarm_mail, watch_mail, mail_service),
    "pilot": (gate_result, all_alarms, alarm_mail, watch_mail, mail_service, model, people),
}


def _look(app: App, check: Callable[[Any], list[Point]]) -> list[Point]:
    try:
        return check(app)
    except Stop as error:
        why = error.short if isinstance(error, Empty) else one_line(str(error))
        return [Point(UNKNOWN, f"{check.__name__.replace('_', ' ')}: {why}")]
    except Exception as error:      # an answer of another shape than AWS documents is no answer
        return [Point(UNKNOWN, f"{check.__name__.replace('_', ' ')}: no usable answer ({type(error).__name__})")]


def _report(app: App, checks: Sequence[Callable[[Any], list[Point]]]) -> list[Point]:
    points: list[Point] = []
    told: dict[str, str] = app.memo.setdefault("reasons", {})      # a reason, and the first check that had it
    for check in checks:
        for point in _look(app, check):
            points.append(point)
            name, _, why = point.text.partition(": ")
            if point.state == UNKNOWN and why in told:          # one missing sign-in stops many checks
                point = point._replace(text=f'{name}: for the same reason as "{told[why]}" above')
            elif point.state == UNKNOWN and why:
                told[why] = name
            app.say(str(point))
    return points


def preflight(app: App, stage: str | None) -> int:
    checks = STAGES[stage] if stage else (aws_cli, plugin, docker, git)
    try:
        app.settings  # noqa: B018 - reads the file
    except Stop as stop:
        points = _report(app, [check for check in checks if check in (aws_cli, plugin, docker, git)])
        app.say(str(Point(MISSING, f"the settings file: {one_line(str(stop))}")))
        app.say(str(Point(UNKNOWN, "everything else, because the settings file comes first")))
        return 1
    if stage:
        points = _report(app, checks)
    else:
        points = _report(app, checks)
        seen = set(checks)
        for name, more in STAGES.items():
            app.say(f"-- {name}")
            points += _report(app, [check for check in more if check not in seen])
            seen.update(more)
    left = sum(point.state != READY for point in points)
    app.say(f"{len(points) - left} of {len(points)} points are ready. This tool ticks no box: the owner does, in docs/release/PRR.md, with the evidence.")
    return 1 if left else 0


def status(app: App) -> int:
    """How the host is now, from the outside."""
    the_host = _report(app, (host, alarm_mail, host_alarms))
    # the host can be well before the product has ever run, and its watcher cannot
    the_watcher = _report(app, (watch_mail, watch_alarms))
    if any(point.state != READY for point in the_host):
        app.say("Not everything is well. Work on the lines above from the top; without a host, begin with: " + command("stack host --plan"))
        return 1
    if any(point.state != READY for point in the_watcher):
        silent = any("switched off" in point.text for point in the_watcher)
        app.say("Not everything is well: the mails of the watcher are off." if silent else
                "The host itself is well. The lines about the watcher are what is left; before the first start of the product only its mail has to be confirmed.")
        return 1
    app.say("The host is well, as far as AWS can see it.")
    return 0
