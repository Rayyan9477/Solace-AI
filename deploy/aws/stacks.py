"""The four CloudFormation stacks of the staging host, the check of the grant and the choice of the model (WS-03.F9).

A stack changes in two steps. ``--plan`` makes a change set and shows it; ``--execute NAME`` runs that one and no other,
and only while it still says what was shown. What holds the data of the users (``KEEP``) is never removed or replaced, and a
state that the tool does not know stops it.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import yaml

from deploy.aws.calls import (
    ACCOUNT,
    AWS_DIR,
    BOUNDARY_ARN,
    DEPLOYER_USER,
    HOST_STACK,
    REGION,
    WATCH_STACK,
    AwsError,
    Stop,
    command,
    one_line,
)

if TYPE_CHECKING:
    from deploy.aws.calls import App, Clients

NO_ZONE: Final = "HOSTEDZONEIDNOTSET"
POLICY_LIMIT, BODY_LIMIT = 6144, 51200
CHANGE_SET: Final = r"owner-[0-9]{14}"
POLL_SECONDS, PLAN_POLLS, RUN_POLLS = 15, 40, 360
#: the vCPUs that each size needs, and the quota that counts them (EC2 user guide, "On-Demand Instance quotas")
VCPUS: Final = {"m5.xlarge": 4, "m5.2xlarge": 8, "t3.xlarge": 4, "t3.2xlarge": 8}
QUOTA_CODE: Final = "L-1216C47A"
#: the instance runs the product; the others hold what cannot be made again
KEEP: Final = ("Instance", "DataVolume", "BackupBucket", "BackupKmsKey")
#: the alarms of solace-staging-watch.yaml, whose names are fixed
WATCH_ALARMS: Final = tuple(f"{WATCH_STACK}-{name}" for name in ("alert-path", "mail-relay", "edge"))


@dataclass(frozen=True)
class Stack:
    name: str
    who: str
    template: str       # the file in infrastructure/aws-staging; empty for the grant, which is built from four files
    needs: tuple[str, ...]
    after: str


STACKS: Final = {
    "grant": Stack("solace-grant", "admin", "", ("admin_profile",),
                   f"Next: see that every right works as planned: {command('check-grant')}"),
    "mail": Stack("solace-mail", "admin", "solace-mail.yaml", ("admin_profile", "domain", "crisis_mail_from"),
                  "Next: when the DNS is not in Route 53, make the DKIM records above there. Then ask for production access: AWS console, "
                  "Amazon SES, Account dashboard, Request production access (X-03). Until AWS agrees, only verified mailboxes get mail. "
                  f"Meanwhile go on with the language model: {command('models')}"),
    "host": Stack(HOST_STACK, "deployer", "solace-staging.yaml",
                  ("deployer_profile", "environment", "domain", "subnet_id", "instance_type", "on_call_email"),
                  "Next: open the mail from AWS in the on-call mailbox and choose \"Confirm subscription\". When hosted_zone_id is empty, make "
                  f"the A records of the domain and its names yourself, to the address PublicIp. Wait 15 minutes, then: {command('status')}. "
                  f"When the host is well: {command('stack watch')}"),
    # with the admin profile: CloudFormation needs rights for a budget that the grant leaves out
    "watch": Stack(WATCH_STACK, "admin", "solace-staging-watch.yaml", ("admin_profile", "on_call_email", "monthly_budget_usd"),
                   "Next: AWS sends a second mail to the on-call mailbox. Open it too and choose \"Confirm subscription\". The three alarms of this "
                   "stack may mail once now and say ALARM until the first start of the product: that is expected, so do not wait for them. "
                   f"Then see whether the release gate can start: {command('preflight --for gate')}"),
}


# --------------------------------------------------------------------------- templates and parameters


class _Tolerant(yaml.SafeLoader):
    """Reads a CloudFormation template; what ``!Ref`` and the like stand for is not needed here."""


_Tolerant.add_multi_constructor("!", lambda loader, suffix, node: None)


def template_parameters(text: str) -> dict[str, bool]:
    """The parameters of a template: name -> whether it has a default."""
    document = yaml.load(text, Loader=_Tolerant)  # noqa: S506 - a SafeLoader
    return {name: "Default" in row for name, row in (document.get("Parameters") or {}).items()}


#: the policies of the grant: logical id, the name in IAM, the file, whether the deployer gets it
_POLICIES: Final = (
    # the boundary grants nothing and is attached to nobody: it is the most that a solace-staging-* role may hold
    ("Boundary", "solace-staging-boundary", "solace-staging-boundary.json", False),
    ("RolesPolicy", "SolaceStagingRolesForMedCodexLocal", "solace-staging-roles-policy.json", True),
    ("DeployerPolicy", "SolaceStagingDeployerForMedCodexLocal", "solace-staging-deployer-policy.json", True),
    ("HostPolicy", "SolaceStagingHostForMedCodexLocal", "solace-staging-deployer-host-policy.json", True),
)


def grant_template(root: Path, zone_id: str) -> str:
    """The stack of the grant, from the four JSON files as they are. Without a zone the DNS rights match no zone."""
    resources = {}
    for logical, name, file, attached in _POLICIES:
        try:
            document = json.loads((root / AWS_DIR / file).read_text(encoding="utf-8").replace(NO_ZONE, zone_id or NO_ZONE))
        except (OSError, ValueError) as error:
            raise Stop(f"the policy file {AWS_DIR}/{file} cannot be read ({type(error).__name__}). Get the files of the repository again") from None
        if (size := len(re.sub(r"\s", "", json.dumps(document)))) > POLICY_LIMIT:
            raise Stop(f"the policy file {AWS_DIR}/{file} has {size} characters, and AWS takes {POLICY_LIMIT} at most. "
                       "Nothing was changed; somebody has to shorten the file")
        resources[logical] = {"Type": "AWS::IAM::ManagedPolicy", "Properties": {
            "ManagedPolicyName": name, "PolicyDocument": document, **({"Users": [DEPLOYER_USER]} if attached else {})}}
    return json.dumps({"AWSTemplateFormatVersion": "2010-09-09",
                       "Description": f"The rights of the user {DEPLOYER_USER} for the solace-staging host, and the boundary of its roles.",
                       "Resources": resources}, separators=(",", ":"))


def _body(app: App, stack: Stack) -> str:
    if stack.template:
        path = app.root / AWS_DIR / stack.template
        if not path.is_file():
            raise Stop(f"the template {AWS_DIR}/{stack.template} is missing. Get the files of the repository again")
        body = path.read_text(encoding="utf-8")
    else:
        body = grant_template(app.root, app.settings.text("hosted_zone_id"))
    if len(body.encode("utf-8")) > BODY_LIMIT:
        raise Stop(f"the template of {stack.name} is larger than the {BODY_LIMIT} bytes that AWS takes. Nothing was changed")
    return body


def values(app: App, stack: Stack) -> dict[str, str]:
    """What the owner's settings say for the parameters of this template."""
    text = app.settings.text
    dns = {"DomainName": text("domain"), "HostedZoneId": text("hosted_zone_id")}
    if stack is STACKS["mail"]:
        return {**dns, "SenderAddress": text("crisis_mail_from")}
    if stack is STACKS["watch"]:
        return {"OnCallEmail": text("on_call_email"), "HostStackName": HOST_STACK, "MonthlyBudgetUsd": text("monthly_budget_usd")}
    if stack is STACKS["host"]:
        return {**dns, "EnvironmentName": text("environment"), "InstanceType": text("instance_type"), "SubnetId": text("subnet_id"),
                "OnCallEmail": text("on_call_email"), "BedrockInvokeResourceArns": text("bedrock_model_arns")}
    return {}


def _parameters(app: App, stack: Stack, body: str, live: Mapping[str, Any] | None, given: Mapping[str, str]) -> list[dict[str, Any]]:
    """Every parameter of the template: from the settings, as it is in the stack, or the default of the template."""
    declared = template_parameters(body) if stack.template else {}
    if lost := sorted(set(given) - set(declared)):
        raise Stop(f"the template {stack.template} does not take {', '.join(lost)}, so a value of your settings would be lost. "
                   "Nothing was changed; the tool and the template do not belong together")
    present = {row["ParameterKey"] for row in (live or {}).get("Parameters", [])}
    rows: list[dict[str, Any]] = []
    for name, has_default in declared.items():
        if name in given:
            rows.append({"ParameterKey": name, "ParameterValue": given[name]})
            app.say(f"  {name} = {given[name] or ('the newest Amazon image' if name == 'PinnedAmiId' else '(empty)')}")
        elif name in present:       # left out, it would fall back to the default of the template
            rows.append({"ParameterKey": name, "UsePreviousValue": True})
        elif not has_default:
            raise Stop(f"the template {stack.template} wants the parameter {name}, which this tool does not know. Nothing was changed")
    return rows


# --------------------------------------------------------------------------- the state of a stack


def outputs(live: Mapping[str, Any] | None) -> dict[str, str]:
    return {row["OutputKey"]: row["OutputValue"] for row in (live or {}).get("Outputs", [])}


def find(aws: Clients, name: str) -> dict[str, Any] | None:
    """The stack, or None when there is none."""
    try:
        found = aws.cfn.describe_stacks(StackName=name)["Stacks"]
    except AwsError as error:
        if error.code == "ValidationError" and "does not exist" in error.detail:
            return None
        raise
    return found[0] if found else None


_DONE = ("CREATE_COMPLETE", "UPDATE_COMPLETE")
_STEADY = (*_DONE, "UPDATE_ROLLBACK_COMPLETE")


def _usable(app: App, aws: Clients, stack: Stack) -> dict[str, Any] | None:
    """The stack when it can be changed, None when it has to be made. Every other state stops, in words."""
    live = find(aws, stack.name)
    status = live["StackStatus"] if live else ""
    if live is None or status == "REVIEW_IN_PROGRESS":      # only a plan was made so far
        return None
    if status in _STEADY:
        return live
    if status == "ROLLBACK_COMPLETE":
        _say_failures(app, aws, stack)
        raise Stop(_undone(app, stack))
    if status.endswith("_IN_PROGRESS"):
        raise Stop(f"AWS is still at work on the stack {stack.name} ({status}). Wait a few minutes and repeat the command")
    raise Stop(f"the stack {stack.name} is in the state {status}, which this tool does not repair. Nothing was changed. "
               "Look at the stack in the AWS console under CloudFormation, column \"Events\", with the person who helps you")


def _undone(app: App, stack: Stack) -> str:
    left = " A backup bucket and its key can be left over (DEPLOY.md, section 8)." if stack is STACKS["host"] else ""
    return (f"the first creation of the stack {stack.name} failed, and AWS has undone it. An empty shell is left, which must go before "
            f"the next try: {aws_command(app, stack.who, f'cloudformation delete-stack --stack-name {stack.name}')}.{left} "
            "Correct the cause above, then plan again")


def aws_command(app: App, who: str, text: str) -> str:
    """A command of the AWS CLI on one line, which PowerShell takes as it is."""
    return f"aws {text} --profile \"{app.settings.text(f'{who}_profile') or f'{who.upper()}_PROFILE'}\" --region {REGION}"


def watcher_mails(app: App, switch: str) -> str:
    """The command that switches the mails of the watcher off for a planned stop, or on again (DEPLOY.md 3.1)."""
    return aws_command(app, "admin", f"cloudwatch {switch}-alarm-actions --alarm-names {' '.join(WATCH_ALARMS)}")


def _failures(aws: Clients, stack: Stack) -> list[str]:
    """The causes of the last run, the first one first. What failed only because another part did is left out."""
    found = []
    for page in aws.cfn.get_paginator("describe_stack_events").paginate(StackName=stack.name):
        for event in page["StackEvents"]:
            status, reason = event.get("ResourceStatus", ""), event.get("ResourceStatusReason", "")
            if event.get("LogicalResourceId") == stack.name and status in ("CREATE_IN_PROGRESS", "UPDATE_IN_PROGRESS"):
                return found[::-1]      # here the last run began
            if status.endswith("_FAILED") and "cancelled" not in reason.lower():
                found.append(f"{event['LogicalResourceId']} ({event.get('ResourceType', '?')}): {one_line(reason)}")
    return found[::-1]


def _say_failures(app: App, aws: Clients, stack: Stack) -> None:
    try:
        causes = _failures(aws, stack)
    except AwsError as error:
        causes = [f"not known: {error}"]
    app.say("What failed first:")
    for cause in causes[:3] or ["AWS names no cause; look at the events of the stack in the AWS console"]:
        app.say(f"  {cause}")


# --------------------------------------------------------------------------- what is looked at before a plan


def _older_roles(aws: Clients) -> None:
    """The grant cannot check the boundary of a role that exists, so an older role would escape it. By ARN: a path counts too."""
    loose = []
    for page in aws.iam.get_paginator("list_roles").paginate():
        for role in page["Roles"]:
            if ":role/solace-staging-" not in role["Arn"]:
                continue
            # the list never shows a boundary
            full = aws.iam.get_role(RoleName=role["RoleName"])["Role"]
            if full.get("PermissionsBoundary", {}).get("PermissionsBoundaryArn") != BOUNDARY_ARN:
                loose.append(role["RoleName"])
    if loose:
        raise Stop(f"older roles are not held by the boundary: {', '.join(loose)}. Delete them first (DEPLOY.md, section 8, has the commands). "
                   "Nothing was changed")


def _before_grant(app: App, aws: Clients, live: Mapping[str, Any] | None) -> None:
    _older_roles(aws)
    settings = app.settings
    if zone_id := settings.text("hosted_zone_id"):
        domain = settings.need("domain")[0]
        zone = aws.zones.get_hosted_zone(Id=zone_id)["HostedZone"]
        name = zone["Name"].rstrip(".")
        if zone.get("Config", {}).get("PrivateZone") or not f".{domain}".endswith(f".{name}"):
            raise Stop(f"hosted_zone_id is the zone {name}, which is not the public zone of your domain. The grant would open the wrong zone. "
                       "Correct the settings file; nothing was changed")
    size = settings.text("instance_type") or "m5.xlarge"
    try:
        quota = aws.quotas.get_service_quota(ServiceCode="ec2", QuotaCode=QUOTA_CODE)["Quota"]["Value"]
        enough = "enough" if quota >= VCPUS[size] else (
            "too small: ask for more in the AWS console, Service Quotas, Amazon EC2, \"Running On-Demand Standard\"")
        app.say(f"vCPU quota of the account in {REGION}: {quota:g}. A host of the size {size} needs {VCPUS[size]}: {enough}.")
    except AwsError as error:
        app.say(f"vCPU quota: not checked, because {error}.")
    if live is None:
        for _, name, _, _ in _POLICIES:
            arn = f"arn:aws:iam::{ACCOUNT}:policy/{name}"
            try:
                aws.iam.get_policy(PolicyArn=arn)
            except AwsError as error:
                if error.code != "NoSuchEntity":
                    raise
                continue
            raise Stop(f"the policy {name} was made by hand, so a stack cannot make it again. Either keep the manual way of DEPLOY.md, section "
                       "0.1, or detach and delete the policies in the AWS console (IAM, Policies) and plan again. Nothing was changed")


def _same_environment(app: App, live: Mapping[str, Any], *, makes_a_stack: bool = False) -> None:
    """The harmless remedy first: most often the settings file is what is wrong. Only a command that makes stacks names the other way."""
    wanted = app.settings.need("environment")[0]
    present = next((row.get("ParameterValue") for row in live.get("Parameters", []) if row["ParameterKey"] == "EnvironmentName"), None)
    if not present:
        raise Stop("the host stack does not say for which environment it was made. Nothing was changed. Ask the person who helps you")
    if present != wanted:
        other = (" Only when you really want another host for another environment: that is a new stack, and DEPLOY.md, section 8, first deletes "
                 "this host with its database." if makes_a_stack else "")
        raise Stop(f"the host was made as {present}, and your settings say {wanted}. Nothing was changed. A host keeps its environment. "
                   f"Correct the line environment in your settings file to {present}.{other}")


def _same_mailbox(app: App, live: Mapping[str, Any]) -> None:
    """AWS cannot change the mails of a budget, and its name is taken, so CloudFormation would fail in the middle."""
    present = next((row.get("ParameterValue") for row in live.get("Parameters", []) if row["ParameterKey"] == "OnCallEmail"), None)
    if present and present != app.settings.text("on_call_email"):
        raise Stop(f"the stack {WATCH_STACK} mails to another address than on_call_email of your settings, and AWS cannot change that in a stack "
                   f"that exists. Nothing was changed. Delete the stack: "
                   f"{aws_command(app, 'admin', f'cloudformation delete-stack --stack-name {WATCH_STACK}')}. Wait until it is gone, which takes a "
                   f"few minutes, and make it again: {command('stack watch --plan')}. Until then nobody outside watches the host")


def instance(aws: Clients, instance_id: str) -> dict[str, Any]:
    found = [row for group in aws.ec2.describe_instances(InstanceIds=[instance_id])["Reservations"] for row in group["Instances"]]
    return found[0] if found else {}


def _running_image(aws: Clients, live: Mapping[str, Any]) -> str:
    host = outputs(live).get("InstanceId", "")
    image = instance(aws, host).get("ImageId") if host else None
    if not image:
        raise Stop("the image of the running host cannot be read. Without it AWS could replace the host by a newer image. Nothing was changed")
    return str(image)


# --------------------------------------------------------------------------- the plan


def _read_change_set(app: App, aws: Clients, stack: Stack, name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The change set when AWS has finished it, with the changes of all its pages."""
    for _ in range(PLAN_POLLS):
        first = aws.cfn.describe_change_set(StackName=stack.name, ChangeSetName=name)
        if first["Status"] not in ("CREATE_PENDING", "CREATE_IN_PROGRESS"):
            break
        app.sleep(POLL_SECONDS)
    else:
        raise Stop(f"AWS did not finish the plan {name} in {PLAN_POLLS * POLL_SECONDS // 60} minutes. Nothing was changed; plan again later")
    changes, page = list(first.get("Changes", [])), first
    while page.get("NextToken"):
        page = aws.cfn.describe_change_set(StackName=stack.name, ChangeSetName=name, NextToken=page["NextToken"])
        changes += page.get("Changes", [])
    return first, [row["ResourceChange"] for row in changes if "ResourceChange" in row]


def _causes(row: Mapping[str, Any]) -> set[str]:
    """The properties whose change can force a new resource."""
    targets = [detail.get("Target", {}) for detail in row.get("Details", [])]
    return {target.get("Name", "?") for target in targets if target.get("RequiresRecreation") != "Never"}


def refused(changes: Sequence[Mapping[str, Any]], *, replace: bool) -> list[str]:
    """Why a plan for an existing host may not run. Anything that is not known to keep the data counts against it."""
    found = []
    for row in changes:
        name = row["LogicalResourceId"]
        if name not in KEEP:
            continue
        action, replacement, causes = row["Action"], row.get("Replacement"), _causes(row)
        kept = action == "Modify" and replacement == "False"
        if name == "Instance" and replace:
            kept = action == "Modify"
        elif name == "Instance" and action == "Modify" and replacement == "Conditional":
            # these two stop and start the host
            kept = bool(causes) and causes <= {"InstanceType", "UserData"}
        elif name == "DataVolume" and replace and action == "Modify" and replacement == "Conditional":
            # it follows the zone of the new host, and the subnet stays the same
            kept = causes == {"AvailabilityZone"}
        if not kept:
            what = {"Remove": "removed", "Add": "made anew"}.get(action, "replaced")
            found.append(f"{name} would or could be {what}")
    if replace and not any(row["LogicalResourceId"] == "Instance" and row.get("Replacement") == "True" for row in changes):
        found.append("the plan makes no new host")
    return found


def _digest(changes: Sequence[Mapping[str, Any]]) -> str:
    rows = sorted(json.dumps(row, sort_keys=True, default=str) for row in changes)
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _record(app: App, key: str) -> Path:
    return app.folder / "plans" / f"{key}.json"


def _command_of(key: str) -> str:
    return key if key == "replace-host" else f"stack {key}"


def _say_policies(app: App, key: str) -> None:
    if key == "grant":
        for _, name, file, attached in _POLICIES:
            app.say(f"  {name} from {file}, {f'for the user {DEPLOYER_USER}' if attached else 'the limit of its roles, attached to nobody'}")


def dry(app: App, key: str) -> int:
    """What the command would do, from the settings and the files alone."""
    stack = STACKS["host" if key == "replace-host" else key]
    app.settings.need(*stack.needs)
    body = _body(app, stack)
    calls = [("cfn", "describe_stacks"), ("cfn", "create_change_set"), ("cfn", "execute_change_set")]
    along = [("cfn", "describe_change_set"), ("cfn", "describe_stack_events")]
    if key == "grant":
        calls = [("iam", "list_roles"), ("quotas", "get_service_quota"), *calls]
        along = [("iam", "get_role"), ("iam", "get_policy"), ("zones", "get_hosted_zone"), *along]
    if stack is STACKS["host"]:
        along = [("ec2", "describe_instances"), *along]
    if key == "replace-host":
        calls = [*calls[:2], ("ec2", "detach_volume"), calls[2]]
        along = [("cfn", "describe_stack_resource"), ("ec2", "describe_volumes"), *along]
    app.show_calls(stack.who, calls, stack=stack.name, along=along)
    app.say(f"Stack {stack.name}:")
    if key == "replace-host":
        app.say("  the newest Amazon image; everything else stays as it is")
    else:
        given = values(app, stack)
        _parameters(app, stack, body, None, given)
        _say_policies(app, key)
    app.say(f"Next: make the plan and look at it: {command(f'{_command_of(key)} --plan')}")
    return 0


def plan(app: App, key: str) -> int:
    """Make a change set, show it, and offer it only when nothing speaks against it."""
    replace = key == "replace-host"
    stack = STACKS["host" if replace else key]
    app.settings.need(*stack.needs)
    body = _body(app, stack)
    aws = app.aws(stack.who, writes=True)
    live = _usable(app, aws, stack)
    if replace and live is None:
        raise Stop(f"there is no host to replace. Make it: {command('stack host --plan')}")
    if stack is STACKS["host"] and live:
        _same_environment(app, live, makes_a_stack=True)
    if key == "grant":
        _before_grant(app, aws, live)
    if key == "watch" and live:
        _same_mailbox(app, live)
    app.say(f"Stack {stack.name}:")
    if replace:
        given = {"PinnedAmiId": ""}         # empty: AWS takes the newest image
    else:
        given = values(app, stack)
        if stack is STACKS["host"] and live:
            given["PinnedAmiId"] = _running_image(aws, live)
        if key == "host" and not given["BedrockInvokeResourceArns"]:
            app.say("  bedrock_model_arns is empty: the host may use no language model")
    parameters = _parameters(app, stack, body, live, given)
    _say_policies(app, key)
    name = f"owner-{app.now():%Y%m%d%H%M%S}"
    aws.cfn.create_change_set(StackName=stack.name, ChangeSetName=name, ChangeSetType="UPDATE" if live else "CREATE", TemplateBody=body,
                              Parameters=parameters, Capabilities=["CAPABILITY_NAMED_IAM"],
                              Tags=[{"Key": "Project", "Value": HOST_STACK}])
    _record(app, key).unlink(missing_ok=True)
    answer, changes = _read_change_set(app, aws, stack, name)
    if answer["Status"] != "CREATE_COMPLETE":
        reason = answer.get("StatusReason", "")
        if "didn't contain changes" in reason or "No updates are to be performed" in reason:
            app.say("Nothing to change: " + ("the host has the newest image already." if replace else "the stack is as your settings say."))
            return 0
        raise Stop(f"AWS cannot make this plan: {one_line(reason)}. Nothing was changed")
    app.say(f"The plan {name} would do this:")
    for row in changes:
        new = {"True": ", REPLACED by a new one", "Conditional": ", perhaps replaced"}.get(row.get("Replacement", ""), "")
        app.say(f"  {row['Action']:<8}{row['LogicalResourceId']}  ({row.get('ResourceType', '?')}){new}")
    if live and stack is STACKS["host"] and (why := refused(changes, replace=replace)):
        raise Stop(f"this plan is not offered: {'; '.join(why)}. Nothing was changed. Ask the person who helps you before you go on")
    record = _record(app, key)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"name": name, "changes": _digest(changes)}), encoding="utf-8")
    app.say("Nothing was changed yet.")
    if replace:
        _say_how_to_stop(app, outputs(live)["InstanceId"])
    elif _restarts(changes):
        app.say("AWS stops the host for this and starts it again. Its secrets are gone afterwards, so have the key ready for `unlock`.")
        _say_how_to_stop(app)
    app.say(f"Next: read the plan. When it is right: {command(f'{_command_of(key)} --execute {name}')}")
    return 0


def _restarts(changes: Sequence[Mapping[str, Any]]) -> bool:
    return any(row["LogicalResourceId"] == "Instance" and row.get("Replacement") == "Conditional" for row in changes)


def _say_how_to_stop(app: App, instance_id: str = "") -> None:
    """A planned stop, as in DEPLOY.md, sections 2.1, 3.1 and 8. Without ``instance_id`` AWS stops the host by itself."""
    app.say("Before you run it, stop the product, one step after the other. When it was never started on this host, leave steps 1 to 4 out. "
            "On the host, first type the lines `cd` and `export` of DEPLOY.md, section 6.5, as root.")
    app.say("  1. On the host: `docker compose run --rm --quiet-build backup status` must say s3, so the last backup is in the bucket.")
    app.say("  2. On this computer: switch the mails of the watcher off, or the person on call gets three mails for a stop that is planned "
            "(DEPLOY.md, section 3.1). From then on nobody hears when the alerts die:")
    app.say(f"     {watcher_mails(app, 'disable')}")
    app.say("  3. On the host: stop the services in order (docs/runbooks/deploy.md), and read what they say.")
    app.say("  4. On the host: `docker compose stop`, so that the backup agent sends its last files (DEPLOY.md, section 8).")
    if instance_id:
        app.say("  5. On this computer: stop the host itself:")
        app.say(f"     {aws_command(app, 'deployer', f'ec2 stop-instances --instance-ids {instance_id}')}")


def _shipped_file(app: App) -> Path:
    return app.folder / f"shipped-{app.settings.text('environment')}.txt"


def shipped(app: App) -> list[str]:
    """The commits that arrived on the host from this computer, the last one first."""
    try:
        return re.findall(r"^[0-9a-f]{40}$", _shipped_file(app).read_text(encoding="utf-8"), re.M)[::-1]
    except OSError:
        return []


def remember_shipped(app: App, rev: str) -> None:
    if shipped(app)[:1] != [rev]:
        with _shipped_file(app).open("a", encoding="utf-8") as file:
            file.write(f"{rev}\n")


def _say_after(app: App, stack: Stack, *, replace: bool, restarts: bool, update: bool) -> None:
    """What comes after a run that went well."""
    on_host = "there `sudo -i`, then `unlock` and `first-start` of /opt/solace/deploy/host/solace-host.sh"
    mails_on = (f"When the three alarms of {WATCH_STACK} say OK, which takes about 15 minutes, switch their mails on again (DEPLOY.md, section 3.1): "
                f"{watcher_mails(app, 'enable')}")
    if replace:
        app.say("Next: the volume and the address are the old ones, but the new host has no code, no settings and no secrets yet. "
                f"Wait 15 minutes and look at it: {command('status')}")
        last, *older = shipped(app) or ["COMMIT"]
        known = ("The last one that arrived from this computer is in the command" if last != "COMMIT" else
                 "This computer has sent none; its id is the first line of `git log -1` in a checkout of it")
        app.say(f"Then send it the commit that ran before: {command(f'ship --rev {last} --apply')}. {known}. When the product was rolled back on the old host, "
                "the last upgrade failed, or another computer sent a newer one, take the commit that really ran"
                + (f"; the one before it was {older[0]}" if older else "") + ".")
        app.say(f"Then open a session: {command('session')}, {on_host}")
        app.say(mails_on)
    elif restarts:
        app.say(f"Next: open a session: {command('session')}, {on_host}")
        app.say(mails_on)
    else:
        app.say(f"Next: {command('status')}" if update and stack is STACKS["host"] else stack.after)


# --------------------------------------------------------------------------- the run


def execute(app: App, key: str, name: str) -> int:
    """Run the change set that ``plan`` has shown, and wait for its end."""
    replace = key == "replace-host"
    stack = STACKS["host" if replace else key]
    again = f"Plan again: {command(f'{_command_of(key)} --plan')}"
    try:
        shown = json.loads(_record(app, key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        shown = {}
    if not re.fullmatch(CHANGE_SET, name) or shown.get("name") != name:
        raise Stop(f"this command runs only the last plan that it has shown, and that is not one. Nothing was changed. {again}")
    aws = app.aws(stack.who, writes=True)
    live = _usable(app, aws, stack)
    if stack is STACKS["host"] and live:
        _same_environment(app, live, makes_a_stack=True)
    if key == "grant":
        _older_roles(aws)
    answer, changes = _read_change_set(app, aws, stack, name)
    if (answer["Status"], answer.get("ExecutionStatus")) != ("CREATE_COMPLETE", "AVAILABLE") or _digest(changes) != shown.get("changes"):
        raise Stop(f"the plan {name} is no longer what was shown. Nothing was changed. {again}")
    volume = _free_the_volume(app, aws, live or {}) if replace else ""
    before = (live or {}).get("StackStatus", "REVIEW_IN_PROGRESS"), (live or {}).get("LastUpdatedTime")
    _start(app, aws, stack, name, before, volume, live)
    _record(app, key).unlink(missing_ok=True)
    app.say(f"AWS is at work on the stack {stack.name}. This takes some minutes; you may leave the window open.")
    now = _wait(app, aws, stack, before)
    if now is None:
        app.say(f"AWS is still not finished, or cannot be asked. {_hands_off(volume)}Look again later: {command('status')}")
        return 1
    if now["StackStatus"] not in _DONE:
        _say_failures(app, aws, stack)
        if now["StackStatus"] in _STEADY:       # everything is as before the run, but for the volume
            _say_how_to_attach(app, volume, live)
        elif volume:
            app.say(f"{_hands_off(volume)}Ask the person who helps you.")
        if now["StackStatus"] == "ROLLBACK_COMPLETE":
            app.say(f"FAILED: {_undone(app, stack)}")
        else:
            app.say(f"FAILED: the stack {stack.name} ended as {now['StackStatus']}. {again}, after the cause above is corrected.")
        return 1
    app.say(f"Done: the stack {stack.name} is {now['StackStatus']}.")
    for output, value in outputs(now).items():
        app.say(f"  {output} = {value}")
    _say_after(app, stack, replace=replace, restarts=_restarts(changes), update=live is not None)
    return 0


def _start(app: App, aws: Clients, stack: Stack, name: str, before: tuple[str, Any], volume: str, live: Mapping[str, Any] | None) -> None:
    """Start the run. An error of this one call does not say that nothing began: the answer can get lost after AWS has taken the plan.
    So the stack and the plan are read, and the way back to the old host is shown only when both say that nothing began."""
    unknown = (f"AWS may have begun with the plan {name}, and that is not known here. {_hands_off(volume)}Look first at the stack {stack.name} in the "
               f"AWS console under CloudFormation, and at the host: {command('status')}. When nothing has begun, repeat the command")
    try:
        try:
            aws.cfn.execute_change_set(StackName=stack.name, ChangeSetName=name)
            return
        except Stop as error:
            refusal = error
        app.sleep(POLL_SECONDS)         # what AWS has taken shows only after a moment
        try:
            now = find(aws, stack.name) or {}
            execution = aws.cfn.describe_change_set(StackName=stack.name, ChangeSetName=name).get("ExecutionStatus")
        except Stop:
            raise Stop(unknown) from None
    except KeyboardInterrupt:
        app.say(unknown)
        raise
    if execution in ("EXECUTE_IN_PROGRESS", "EXECUTE_COMPLETE"):
        app.say("The answer of AWS got lost, but AWS has begun with the plan.")
        return
    if execution not in ("AVAILABLE", "UNAVAILABLE", "OBSOLETE") or (now.get("StackStatus"), now.get("LastUpdatedTime")) != before:
        raise Stop(unknown)
    _say_how_to_attach(app, volume, live)
    raise refusal


def _wait(app: App, aws: Clients, stack: Stack, before: tuple[str, Any]) -> dict[str, Any] | None:
    """The stack at the end of the run. The end state of an earlier run, still shown right after the start, does not count."""
    begun, errors = False, 0
    for _ in range(RUN_POLLS):
        app.sleep(POLL_SECONDS)
        try:
            now = find(aws, stack.name)
        except AwsError:
            errors += 1
            if errors >= 10:
                return None
            continue
        errors = 0
        if now is None:
            return None
        if now["StackStatus"].endswith("_IN_PROGRESS"):
            begun = True
        elif begun or (now["StackStatus"], now.get("LastUpdatedTime")) != before:
            return now
    return None


def _hands_off(volume: str) -> str:
    """While AWS is or may be at work on a new host, the volume belongs to that one."""
    return f"Attach no volume and start no host by hand before the stack is at rest: a new host needs the data volume {volume}. " if volume else ""


def _say_how_to_attach(app: App, volume: str, live: Mapping[str, Any] | None) -> None:
    """A replacement that did not happen leaves the old host without its data. Docker does not start there until the volume is back."""
    if volume:
        old = outputs(live).get("InstanceId", "")
        app.say("The old host is still there, stopped, and its data volume is or will be detached. To go back to it, attach the volume and start the "
                "host. When AWS says that the volume is in use, wait a minute and repeat; when it stays so, it never left, and only the start is needed:")
        app.say(f"  {aws_command(app, 'deployer', f'ec2 attach-volume --volume-id {volume} --instance-id {old} --device /dev/sdf')}")
        app.say(f"  {aws_command(app, 'deployer', f'ec2 start-instances --instance-ids {old}')}")


def _free_the_volume(app: App, aws: Clients, live: Mapping[str, Any]) -> str:
    """CloudFormation attaches the data volume to the new host before it lets the old one go, so it has to be free first."""
    old = outputs(live).get("InstanceId", "")
    state = instance(aws, old).get("State", {}).get("Name", "unknown") if old else "unknown"
    if state != "stopped":
        _say_how_to_stop(app, old)
        raise Stop(f"the host is {state}, not stopped. Nothing was changed. Stop it as above and repeat the command")
    volume = aws.cfn.describe_stack_resource(StackName=HOST_STACK, LogicalResourceId="DataVolume")["StackResourceDetail"].get("PhysicalResourceId", "")
    row = _volume(aws, volume)
    holders = {one.get("InstanceId"): one.get("State") for one in row.get("Attachments", []) if one.get("State") != "detached"}
    if set(holders) - {old}:
        raise Stop("the data volume is attached to another machine than the host. Nothing was changed. Ask the person who helps you")
    try:
        if holders.get(old, "detaching") != "detaching":
            aws.ec2.detach_volume(VolumeId=volume, InstanceId=old)
            app.say(f"The data volume {volume} is being detached from the old host.")
        for _ in range(PLAN_POLLS):
            if row.get("State") == "available":
                return str(volume)
            app.sleep(POLL_SECONDS)
            row = _volume(aws, volume)
        raise Stop(f"the data volume did not become free. The host was not replaced; its data is safe on the volume {volume}. Repeat the command later")
    except BaseException:       # Ctrl-C too: from the first call on, the old host may be without its data
        _say_how_to_attach(app, volume, live)
        raise


def _volume(aws: Clients, volume: str) -> dict[str, Any]:
    found = aws.ec2.describe_volumes(VolumeIds=[volume])["Volumes"]
    return found[0] if found else {}


# --------------------------------------------------------------------------- the check of the grant


class Row(NamedTuple):
    expected: str
    actions: tuple[str, ...]
    resource: str
    context: tuple[tuple[str, str], ...] = ()


def _table() -> Iterator[Row]:
    """DEPLOY.md section 0.2. The policies ask for resources and tags, so a question without them gets a denial that is not real."""
    ec2, iam = f"arn:aws:ec2:{REGION}:{ACCOUNT}", f"arn:aws:iam::{ACCOUNT}"
    asked, tagged = (("aws:RequestTag/Project", HOST_STACK),), (("aws:ResourceTag/Project", HOST_STACK),)
    role = f"{iam}:role/solace-staging-role"
    yes, no = "allowed", "implicitDeny"
    watch = f"arn:aws:cloudformation:{REGION}:{ACCOUNT}:stack/{WATCH_STACK}/check"
    yield Row(yes, ("cloudformation:CreateStack", "cloudformation:DescribeStacks"),
              f"arn:aws:cloudformation:{REGION}:{ACCOUNT}:stack/solace-staging/check")
    yield Row(yes, ("cloudformation:DescribeStacks",), watch)
    yield Row(yes, ("ec2:RunInstances",), f"{ec2}:instance/*", asked)
    yield Row(yes, ("ssm:StartSession", "ssm:SendCommand"), f"{ec2}:instance/i-check", (("ssm:resourceTag/Project", HOST_STACK),))
    yield Row(yes, ("ec2:RunInstances",), f"arn:aws:ec2:{REGION}::image/ami-check", (("ec2:Owner", "amazon"),))
    yield Row(yes, ("ec2:RunInstances",), f"{ec2}:security-group/sg-check", tagged)
    yield Row(yes, ("iam:CreateRole", "iam:PutRolePolicy"), role, (("iam:PermissionsBoundary", BOUNDARY_ARN),))
    yield Row(yes, ("iam:PassRole",), role, (("iam:PassedToService", "ec2.amazonaws.com"),))
    yield Row(yes, ("s3:CreateBucket",), "arn:aws:s3:::solace-staging-check")
    yield Row(yes, ("ses:CreateEmailIdentity",), f"arn:aws:ses:{REGION}:{ACCOUNT}:identity/check.example")
    yield Row(yes, ("ec2:DescribeInstances", "ssm:DescribeInstanceInformation", "bedrock:ListInferenceProfiles"), "*")
    yield Row(yes, ("ec2:AuthorizeSecurityGroupIngress",), f"{ec2}:security-group/sg-check", tagged)
    yield Row(yes, ("ec2:CreateVolume",), f"{ec2}:volume/*", asked)
    yield Row(yes, ("ec2:AllocateAddress",), f"{ec2}:elastic-ip/*", asked)
    yield Row(yes, ("kms:CreateKey",), "*", asked)
    yield Row(yes, ("s3:PutBucketObjectLockConfiguration",), "arn:aws:s3:::solace-staging-check")
    yield Row(yes, ("sns:Subscribe",), f"arn:aws:sns:{REGION}:{ACCOUNT}:solace-staging-check", (("sns:Protocol", "email"),))
    yield Row(yes, ("iam:SimulatePrincipalPolicy",), f"{iam}:user/{DEPLOYER_USER}")
    yield Row(no, ("cloudformation:CreateChangeSet", "cloudformation:DeleteStack"), watch)
    yield Row(no, ("iam:CreateRole", "iam:PutRolePolicy", "iam:AttachRolePolicy"), role)
    yield Row(no, ("iam:PutRolePermissionsBoundary", "iam:DeleteRolePermissionsBoundary", "iam:UpdateAssumeRolePolicy"), role)
    yield Row(no, ("iam:CreatePolicyVersion",), BOUNDARY_ARN)
    yield Row(no, ("ec2:RunInstances",), f"arn:aws:ec2:{REGION}::image/ami-check", (("ec2:Owner", ACCOUNT),))
    yield Row(no, ("ec2:RunInstances",), f"{ec2}:security-group/sg-other")
    yield Row(no, ("ec2:TerminateInstances",), f"{ec2}:instance/i-other")
    yield Row(no, ("ssm:GetParameters",), f"arn:aws:ssm:{REGION}:{ACCOUNT}:parameter/check")
    yield Row(no, ("ec2:DeleteVolume",), f"{ec2}:volume/vol-other")
    yield Row(no, ("iam:SimulatePrincipalPolicy",), f"{iam}:user/another")
    yield Row(no, ("kms:ScheduleKeyDeletion", "kms:DisableKey", "kms:PutKeyPolicy"), f"arn:aws:kms:{REGION}:{ACCOUNT}:key/check")
    yield Row("explicitDeny", ("s3:DeleteObjectVersion", "s3:BypassGovernanceRetention"),
              "arn:aws:s3:::solace-staging-backupbucket-check/wal/check")


GRANT_TABLE: Final = tuple(_table())


def grant_problems(aws: Clients) -> list[str]:
    """Where the answer of IAM is not the expected one. AWS only simulates; nothing is done."""
    problems = []
    for row in GRANT_TABLE:
        results = aws.iam.simulate_principal_policy(
            PolicySourceArn=f"arn:aws:iam::{ACCOUNT}:user/{DEPLOYER_USER}", ActionNames=list(row.actions), ResourceArns=[row.resource],
            ContextEntries=[{"ContextKeyName": name, "ContextKeyValues": [value], "ContextKeyType": "string"} for name, value in row.context],
        )["EvaluationResults"]
        answers = {result["EvalActionName"]: result["EvalDecision"] for result in results}
        for action in row.actions:
            if (answer := answers.get(action, "no answer")) != row.expected:
                kind = "missing" if row.expected == "allowed" else "too much" if answer == "allowed" else "another answer"
                problems.append(f"{kind}: {action} on {row.resource} is {answer}, expected {row.expected}")
    return problems


def check_grant(app: App) -> int:
    problems = grant_problems(app.aws("deployer"))
    for problem in problems:
        app.say(problem)
    if problems:
        app.say(f"The grant is not as planned ({len(problems)} differences). The owner brings it up to date: {command('stack grant --plan')} (X-01)")
        return 1
    app.say(f"The grant is as planned: {sum(len(row.actions) for row in GRANT_TABLE)} rights and refusals were checked.")
    app.say(f"Next: {command('stack mail')}")
    return 0


# --------------------------------------------------------------------------- the model


def _foundation_models(aws: Clients) -> dict[str, dict[str, Any]]:
    return {row["modelId"]: row for row in aws.bedrock.list_foundation_models(byProvider="anthropic")["modelSummaries"]}


def _model_values(aws: Clients, wanted: str) -> tuple[str, list[str]]:
    """The two settings for an inference profile, or for a model that is used without one."""
    if model := _foundation_models(aws).get(wanted):
        return wanted, [model["modelArn"]]
    try:
        row = aws.bedrock.get_inference_profile(inferenceProfileIdentifier=wanted)
    except AwsError as error:
        if error.code not in ("ResourceNotFoundException", "ValidationException"):
            raise
        raise Stop(f"the account offers no inference profile and no Anthropic model {one_line(wanted)}. See the list: {command('models')}") from None
    return row["inferenceProfileId"], [row["inferenceProfileArn"], *(model["modelArn"] for model in row["models"])]


def offered(aws: Clients) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """The Anthropic models and inference profiles of the account, by id."""
    found = _foundation_models(aws)
    pages = aws.bedrock.get_paginator("list_inference_profiles").paginate()
    profiles = [row for page in pages for row in page["inferenceProfileSummaries"] if ".anthropic." in row["inferenceProfileId"]]
    return found, {row["inferenceProfileId"]: row for row in profiles}


def models(app: App, *, profile_id: str | None = None, try_id: str | None = None, apply: bool = False) -> int:
    if try_id:
        return _try_model(app, try_id, apply=apply)
    aws = app.aws("deployer")
    if profile_id:
        chosen, arns = _model_values(aws, profile_id)
        app.say("Put these lines into the settings file, in place of the present ones:")
        app.say(f"bedrock_model_id: {chosen}")
        app.say("bedrock_model_arns:")
        for arn in dict.fromkeys(arns):
            app.say(f"  - {arn}")
        app.say(f"Next: one try with your admin profile: {command(f'models --try {profile_id} --apply')}")
        return 0
    found, profiles = offered(aws)
    app.say("Models (use the inference profile where there is one):")
    for name, row in found.items():
        app.say(f"  {name}  {row.get('modelLifecycle', {}).get('status', '?')}  {row['modelArn']}")
    app.say("Inference profiles:")
    for name, row in profiles.items():
        app.say(f"  {name}  {row.get('status', '?')}")
    app.say(f"Next: choose one (X-08) and read its two values: {command('models --profile-id ID')}")
    return 0


#: the calls of the product, as DEPLOY.md 0.4 has them: whose, the room for the answer (2000 of it for reasoning), the time that it waits in ms
TRIES: Final = (("the intent classifier", 2100, 4000), ("the safety assessor", 2300, 1500), ("the chat", 2500, 10000), ("therapy", 3024, None))
#: synthetic, never the words of a person
_SYSTEM: Final = [{"text": "You are a test. Answer with one short JSON object."}]
_MESSAGES: Final = [{"role": "user", "content": [{"text": "Synthetic test: say that it works."}]}]


def _try_model(app: App, name: str, *, apply: bool) -> int:
    if not re.fullmatch(r"[A-Za-z0-9._:-]+", name):
        raise Stop(f"that is no model id. See the list: {command('models')}")
    if not apply:
        app.show_calls("admin", [("runtime", "converse")])
        app.say(f"A made-up sentence goes to {name}, {len(TRIES)} times, in the shape of the calls of the product (DEPLOY.md, section 0.4). It costs a few "
                "cents at most, and the first call accepts the terms of the model.")
        app.say(f"Next: {command(f'models --try {name} --apply')}")
        return 0
    effort = app.settings.text("bedrock_effort")
    more = {"additionalModelRequestFields": {"output_config": {"effort": effort}}} if effort else {}
    aws = app.aws("admin", writes=True)
    wrong = []
    for whose, room, limit in TRIES:
        try:
            answer = aws.runtime.converse(modelId=name, system=_SYSTEM, messages=_MESSAGES, inferenceConfig={"maxTokens": room}, **more)
        except AwsError as error:
            return _refused_model(app, name, error, effort)
        end, took = answer.get("stopReason", "unknown"), answer.get("metrics", {}).get("latencyMs", 0)
        app.say(f"  {whose}: {end} after {took} ms" + (f"; the product waits {limit} ms" if limit else ""))
        if end != "end_turn":
            wrong.append(f"{whose} got no whole answer ({end})")
        elif limit and took >= limit:
            wrong.append(f"{whose} would have given up after {limit} ms")
    if wrong:
        app.say(f"FAILED: {'; '.join(wrong)}. With this model the users would get no answer, or a late one.")
        app.say(("bedrock_effort is low already, so choose" if effort == "low" else "Write low behind bedrock_effort in the settings file and repeat the "
                 "command. When that does not help, choose") + f" another model: {command('models')}")
        return 1
    app.say(f"The model {name} answers, and in time.")
    if app.settings.text("bedrock_model_id") == name:
        app.say(f"Next: {command('stack host')}")
    else:
        app.say(f"Next: put it into the settings file ({command(f'models --profile-id {name}')}), then: {command('stack host')}")
    return 0


def _refused_model(app: App, name: str, error: AwsError, effort: str) -> int:
    if effort and error.code == "ValidationException":
        app.say(f"FAILED: {name} refuses the call ({one_line(error.detail)}). When that is about the effort: this model does not take the bedrock_effort of your "
                "settings, so leave it empty there and repeat the command.")
        return 1
    if error.code not in ("AccessDeniedException", "ResourceNotFoundException"):
        raise error
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html
    app.say(f"FAILED: AWS does not let the account use {name} yet ({error.code}: {one_line(error.detail)}).")
    app.say("For most Anthropic models somebody first fills in a use case form: AWS console, Amazon Bedrock, Model catalog, choose the model. "
            "The first call also needs the rights of AWS Marketplace and a valid way to pay. After that it can take 15 minutes.")
    return 1


def host_outputs(app: App, aws: Clients, *names: str) -> dict[str, str]:
    """The outputs of the host stack. ``Stop`` when there is no host or one of ``names`` is missing."""
    if "host" not in app.memo:
        app.memo["host"] = find(aws, HOST_STACK)
    live = app.memo["host"]
    if live is None or live["StackStatus"] == "REVIEW_IN_PROGRESS":
        raise Stop(f"there is no host yet. Make it: {command('stack host --plan')}")
    found = outputs(live)
    if missing := [name for name in names if not found.get(name)]:
        raise Stop(f"the host stack does not show {', '.join(missing)} (its state is {live['StackStatus']}). Bring it up to date: "
                   f"{command('stack host --plan')}")
    _same_environment(app, live)
    return found

