"""Every AWS call that the owner's tool can make, and the only way to make one (WS-03.F9).

``CALLS`` is the one list: which profile, which operation, the IAM actions behind it with their resources and context, the
values that a parameter may have, and whether the call changes something. A client of ``App.aws`` refuses everything else
before it leaves, and refuses a changing call unless the command asked for the right to write. ``rights()`` gives the list
as (profile, action, resource, context), to compare it with the policies of infrastructure/aws-staging.

boto3 is imported here only, and only when a command needs AWS.
"""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple
from urllib.parse import urlsplit

from scripts.test.release_gate import (
    DEFAULT_OUT,
    DOCUMENT,
    GATE_ACCOUNT,
    GATE_REGION,
    GATE_STACK,
    ROOT,
)

if TYPE_CHECKING:
    from deploy.aws.settings import Settings

ACCOUNT, REGION, HOST_STACK = GATE_ACCOUNT, GATE_REGION, GATE_STACK
DEPLOYER_USER: Final = "MedCodex-Local"
WATCH_STACK: Final = f"{HOST_STACK}-watch"
MAIL_USER: Final = "solace-staging-mail-sender"
BOUNDARY_ARN: Final = f"arn:aws:iam::{ACCOUNT}:policy/solace-staging-boundary"
SESSION_DOCUMENT: Final = "SSM-SessionManagerRunShell"
AWS_DIR: Final = "infrastructure/aws-staging"

#: the names of the clients (those of release_gate.GateClients where it has one) and their AWS services
SERVICES: Final = {
    "sts": "sts", "cfn": "cloudformation", "ec2": "ec2", "ssm": "ssm", "iam": "iam", "s3": "s3", "cloudwatch": "cloudwatch",
    "sns": "sns", "ses": "sesv2", "bedrock": "bedrock", "runtime": "bedrock-runtime", "zones": "route53", "quotas": "service-quotas",
}


class Stop(Exception):
    """The command ends here. The text is for the owner: what is wrong and what comes next."""


class NotListed(RuntimeError):
    """The tool tried a call that ``CALLS`` does not allow. It never left."""


class AwsError(Stop):
    """AWS refused a call, or could not be asked. ``str()`` is one sentence with the next step."""

    def __init__(self, code: str, detail: str, action: str, who: str, profile: str) -> None:
        self.code, self.detail = code, detail
        self.response = {"Error": {"Code": code}}      # what release_gate._code reads
        super().__init__(_explain(code, detail, action, who, profile))


# --------------------------------------------------------------------------- the list

_EC2 = f"arn:aws:ec2:{REGION}:{ACCOUNT}"
_STACK = f"arn:aws:cloudformation:{REGION}:{ACCOUNT}:stack"
_TAGGED = {"aws:ResourceTag/Project": GATE_STACK}
_SSM_TAGGED = {"ssm:resourceTag/Project": GATE_STACK}
_OURS = {"aws:ResourceAccount": ACCOUNT}
_ARTIFACTS = "arn:aws:s3:::solace-staging-artifactbucket-*"
_AMI = f"arn:aws:ssm:{REGION}::parameter/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
_DEPLOYER_STACKS = {"StackName": GATE_STACK}
_ADMIN_STACKS = {"StackName": rf"solace-(grant|mail)|{WATCH_STACK}"}
_ID = r"i-[0-9a-f]{8,17}"


class Right(NamedTuple):
    who: str
    action: str
    resource: str
    context: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Call:
    """One operation of one profile. ``grants`` are (action, resource, context); ``only`` are the values a parameter may have."""

    who: str
    client: str
    operation: str
    grants: tuple[tuple[str, str, Mapping[str, str]], ...] = ()
    only: Mapping[str, str] = field(default_factory=dict)
    writes: bool = False


def _call(who: str, client: str, operation: str, action: str = "", resources: str | Sequence[str] = "*",
          context: Mapping[str, str] | None = None, *, only: Mapping[str, str] | None = None, writes: bool = False,
          more: Sequence[tuple[str, str, Mapping[str, str]]] = ()) -> Call:
    places = [resources] if isinstance(resources, str) else list(resources)
    grants = tuple((action, place, context or {}) for place in places) if action else ()
    return Call(who, client, operation, (*grants, *more), only or {}, writes)


def _stack_calls(who: str, stacks: Mapping[str, str], names: Sequence[str], *, reads: Sequence[str] = ()) -> list[Call]:
    """``reads`` are stacks of somebody else, of which this profile may read the state and the outputs only."""
    on = [f"{_STACK}/{name}/*" for name in names]
    tags = [("cloudformation:TagResource", place, {}) for place in on]
    return [
        _call(who, "cfn", "describe_stacks", "cloudformation:DescribeStacks", [*on, *(f"{_STACK}/{name}/*" for name in reads)],
              only={"StackName": "|".join([stacks["StackName"], *reads])}),
        _call(who, "cfn", "describe_stack_events", "cloudformation:DescribeStackEvents", on, only=stacks),
        _call(who, "cfn", "describe_change_set", "cloudformation:DescribeChangeSet", on, only=stacks),
        # it makes a plan and changes nothing else, but it is no read either
        _call(who, "cfn", "create_change_set", "cloudformation:CreateChangeSet", on, only=stacks, writes=True,
              more=[*tags, *([("ssm:GetParameters", _AMI, {})] if who == "deployer" else [])]),
        _call(who, "cfn", "execute_change_set", "cloudformation:ExecuteChangeSet", on, only=stacks, writes=True),
    ]


CALLS: Final[tuple[Call, ...]] = (
    # AWS answers this one without any right
    _call("deployer", "sts", "get_caller_identity"),
    _call("admin", "sts", "get_caller_identity"),
    *_stack_calls("deployer", _DEPLOYER_STACKS, (HOST_STACK,), reads=(WATCH_STACK,)),
    _call("deployer", "cfn", "describe_stack_resource", "cloudformation:DescribeStackResource", f"{_STACK}/solace-staging/*",
          only=_DEPLOYER_STACKS),
    _call("deployer", "ec2", "describe_instances", "ec2:DescribeInstances"),
    _call("deployer", "ec2", "describe_volumes", "ec2:DescribeVolumes"),
    _call("deployer", "ec2", "describe_subnets", "ec2:DescribeSubnets"),
    _call("deployer", "ec2", "detach_volume", "ec2:DetachVolume", [f"{_EC2}:volume/*", f"{_EC2}:instance/*"], _TAGGED,
          only={"VolumeId": r"vol-[0-9a-f]{8,17}", "InstanceId": _ID}, writes=True),
    _call("deployer", "ssm", "describe_instance_information", "ssm:DescribeInstanceInformation"),
    _call("deployer", "ssm", "get_document", "ssm:GetDocument", f"arn:aws:ssm:{REGION}:{ACCOUNT}:document/{SESSION_DOCUMENT}",
          only={"Name": SESSION_DOCUMENT}),
    _call("deployer", "ssm", "send_command", "ssm:SendCommand", f"{_EC2}:instance/*", _SSM_TAGGED,
          only={"DocumentName": DOCUMENT}, writes=True, more=[("ssm:SendCommand", f"arn:aws:ssm:{REGION}::document/{DOCUMENT}", {})]),
    _call("deployer", "ssm", "get_command_invocation", "ssm:GetCommandInvocation"),
    # the AWS CLI and its plugin make these
    _call("deployer", "cli", "start_session", "ssm:StartSession", f"{_EC2}:instance/*", _SSM_TAGGED, only={"Target": _ID}, more=[
        ("ssm:StartSession", f"arn:aws:ssm:{REGION}:{ACCOUNT}:document/{SESSION_DOCUMENT}", {}),
        *((f"ssm:{end}Session", f"arn:aws:ssm:{REGION}:{ACCOUNT}:session/{DEPLOYER_USER}-*", {}) for end in ("Terminate", "Resume"))]),
    _call("deployer", "s3", "put_object", "s3:PutObject", f"{_ARTIFACTS}/artifacts/*", _OURS, writes=True,
          only={"Bucket": r"(?!.*backupbucket)solace-staging-[a-z0-9-]+", "Key": r"artifacts/[0-9a-z.-]+"}),
    _call("deployer", "cloudwatch", "describe_alarms", "cloudwatch:DescribeAlarms"),
    _call("deployer", "sns", "list_subscriptions_by_topic", "sns:ListSubscriptionsByTopic",
          f"arn:aws:sns:{REGION}:{ACCOUNT}:solace-staging-*"),
    _call("deployer", "ses", "get_account", "ses:GetAccount"),
    _call("deployer", "ses", "get_email_identity", "ses:GetEmailIdentity", f"arn:aws:ses:{REGION}:{ACCOUNT}:identity/*"),
    _call("deployer", "bedrock", "list_foundation_models", "bedrock:ListFoundationModels"),
    _call("deployer", "bedrock", "list_inference_profiles", "bedrock:ListInferenceProfiles"),
    _call("deployer", "bedrock", "get_inference_profile", "bedrock:GetInferenceProfile"),
    _call("deployer", "iam", "simulate_principal_policy", "iam:SimulatePrincipalPolicy", f"arn:aws:iam::{ACCOUNT}:user/{DEPLOYER_USER}",
          only={"PolicySourceArn": f"arn:aws:iam::{ACCOUNT}:user/{DEPLOYER_USER}"}),
    # ---- the owner's admin profile
    *_stack_calls("admin", _ADMIN_STACKS, ("solace-grant", "solace-mail", WATCH_STACK)),
    _call("admin", "iam", "list_roles", "iam:ListRoles"),
    _call("admin", "iam", "get_role", "iam:GetRole", f"arn:aws:iam::{ACCOUNT}:role/solace-staging-*"),
    _call("admin", "iam", "get_policy", "iam:GetPolicy", f"arn:aws:iam::{ACCOUNT}:policy/*"),
    _call("admin", "zones", "get_hosted_zone", "route53:GetHostedZone", "arn:aws:route53:::hostedzone/*"),
    _call("admin", "quotas", "get_service_quota", "servicequotas:GetServiceQuota", f"arn:aws:servicequotas:{REGION}:{ACCOUNT}:ec2/*"),
    _call("admin", "iam", "list_access_keys", "iam:ListAccessKeys", f"arn:aws:iam::{ACCOUNT}:user/{MAIL_USER}", only={"UserName": MAIL_USER}),
    _call("admin", "iam", "create_access_key", "iam:CreateAccessKey", f"arn:aws:iam::{ACCOUNT}:user/{MAIL_USER}",
          only={"UserName": MAIL_USER}, writes=True),
    _call("admin", "iam", "update_access_key", "iam:UpdateAccessKey", f"arn:aws:iam::{ACCOUNT}:user/{MAIL_USER}",
          only={"UserName": MAIL_USER, "Status": "Inactive"}, writes=True),
    # a synthetic sentence, and it costs a few cents at most
    _call("admin", "runtime", "converse", "bedrock:InvokeModel", ["arn:aws:bedrock:*::foundation-model/*",
          f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/*"], only={"modelId": r"[A-Za-z0-9._:-]+"}, writes=True),
)
_INDEX: Final = {(call.who, call.client, call.operation): call for call in CALLS}


def rights() -> Iterator[Right]:
    """The list as single rights, for the comparison with the policies."""
    for call in CALLS:
        for action, resource, context in call.grants:
            yield Right(call.who, action, resource, tuple(context.items()))


def _listed(who: str, client: str, operation: str, *, writes: bool) -> Call:
    call = _INDEX.get((who, client, operation))
    if call is None:
        raise NotListed(f"{client}.{operation} is not in the list of calls of the {who} profile (deploy/aws/calls.py)")
    if call.writes and not writes:
        raise NotListed(f"{client}.{operation} changes something, and this command may only read")
    return call


def _in_bounds(call: Call, arguments: Mapping[str, Any]) -> None:
    for name, pattern in call.only.items():
        if not isinstance(value := arguments.get(name), str) or not re.fullmatch(pattern, value):
            raise NotListed(f"{call.client}.{call.operation} is not allowed with this {name} (deploy/aws/calls.py)")


# --------------------------------------------------------------------------- the clients


class _Guarded:
    """One client of boto3 behind the list. The other methods of the client cannot be reached."""

    def __init__(self, owner: Clients, name: str) -> None:
        self._owner, self._name = owner, name

    def __getattr__(self, operation: str) -> Callable[..., Any]:
        if operation == "get_paginator":
            return self._paginator
        call = _listed(self._owner.who, self._name, operation, writes=self._owner.writes)
        return lambda **arguments: self._send(call, lambda client: getattr(client, operation)(**arguments), arguments)

    def _paginator(self, operation: str) -> _Pages:
        return _Pages(self, _listed(self._owner.who, self._name, operation, writes=self._owner.writes))

    def _send(self, call: Call, send: Callable[[Any], Any], arguments: Mapping[str, Any]) -> Any:
        _in_bounds(call, arguments)
        action = call.grants[0][0] if call.grants else call.operation
        try:
            return send(self._owner.client(self._name))
        except Stop:
            raise
        except Exception as error:
            raise self._owner.error(error, action) from None

    def allow(self, operation: str, **arguments: str) -> None:
        """For a call that another program makes: it must be in the list too."""
        _in_bounds(_listed(self._owner.who, self._name, operation, writes=self._owner.writes), arguments)


class _Pages:
    def __init__(self, guarded: _Guarded, call: Call) -> None:
        self._guarded, self._call = guarded, call

    def paginate(self, **arguments: Any) -> list[dict[str, Any]]:
        return self._guarded._send(self._call, lambda client: list(client.get_paginator(self._call.operation).paginate(**arguments)),
                                   arguments)


class Clients:
    """The clients of one signed-in profile: ``aws.cfn.describe_stacks(...)``. Without ``writes`` it can only read."""

    def __init__(self, who: str, profile: str, make: Callable[[str], Any], *, writes: bool = False) -> None:
        self.who, self.profile, self.writes, self._make = who, profile, writes, make
        self._made: dict[str, Any] = {}

    def __getattr__(self, name: str) -> _Guarded:
        if name not in SERVICES and name != "cli":
            raise AttributeError(name)
        return _Guarded(self, name)

    def client(self, name: str) -> Any:
        if name not in self._made:
            self._made[name] = self._make(name)
        return self._made[name]

    def error(self, error: Exception, action: str) -> AwsError:
        answer = getattr(error, "response", None)
        body = answer.get("Error", {}) if isinstance(answer, dict) else {}
        return AwsError(body.get("Code") or type(error).__name__, str(body.get("Message") or ""), action, self.who, self.profile)


def connect(who: str, profile: str) -> Callable[[str], Any]:
    """The maker of clients of ``profile``. It stops for another region and for an address that is not Amazon's."""
    import boto3
    import botocore.session
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError

    for name in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        if os.environ.get(name, REGION) != REGION:
            raise Stop(f"the variable {name} of this window names another region, and this tool works in {REGION} only. "
                       f"Remove it: Remove-Item Env:{name}")
    if bent := sorted(name for name in os.environ if name.upper().startswith("AWS_ENDPOINT_URL")):
        raise Stop(f"the variable {bent[0]} of this window sends AWS calls to another address. Remove it: Remove-Item Env:{bent[0]}")
    try:
        core = botocore.session.Session(profile=profile)
        config = core.get_scoped_config()
        region = core.get_config_variable("region")
        session = boto3.Session(botocore_session=core, region_name=REGION)
    except BotoCoreError as error:
        raise AwsError(type(error).__name__, "", "the sign-in", who, profile) from None
    if region and region != REGION:
        raise Stop(f"the profile \"{profile}\" is set to the region {region}, and this tool works in {REGION} only. "
                   f"Set it: aws configure set region {REGION} --profile \"{profile}\"")
    if "endpoint_url" in config or "services" in config:
        raise Stop(f"the profile \"{profile}\" sends AWS calls to an address of its own (endpoint_url or services in the file "
                   ".aws/config). Remove that line from the profile")

    def make(name: str) -> Any:
        try:        # botocore reads the credentials here, and some mistakes in a profile show only now
            client = session.client(SERVICES[name], region_name=REGION, config=Config(connect_timeout=10))
        except BotoCoreError as error:
            raise AwsError(type(error).__name__, "", "the sign-in", who, profile) from None
        host = urlsplit(client.meta.endpoint_url).hostname or ""
        if not host.endswith(".amazonaws.com"):
            raise Stop(f"the calls to {SERVICES[name]} would go to an address that is not Amazon's; nothing was sent")
        return client

    make("sts")
    return make


_DENIED = re.compile(r"AccessDenied(Exception)?|UnauthorizedOperation|AuthorizationError(Exception)?|NotAuthorized")
_EXPIRED = re.compile(r"ExpiredToken(Exception)?|RequestExpired|UnauthorizedSSOTokenError|SSOTokenLoadError|TokenRetrievalError|LoginRefreshRequired")
_KEY = re.compile(r"InvalidClientTokenId|UnrecognizedClientException|SignatureDoesNotMatch|AuthFailure|InvalidAccessKeyId|IncompleteSignature")
_NO_PROFILE = re.compile(r"ProfileNotFound|NoCredentialsError|PartialCredentialsError|ConfigNotFound|ConfigParseError|InvalidConfigError|"
                         r"InfiniteLoopConfigError|CredentialRetrievalError")
_NO_NETWORK = re.compile(r"EndpointConnectionError|ConnectTimeoutError|ReadTimeoutError|ConnectionClosedError|SSLError|ProxyConnectionError")
_BUSY = re.compile(r"Throttling(Exception)?|TooManyRequests(Exception)?|RequestLimitExceeded|ServiceUnavailable(Exception)?")


def _explain(code: str, detail: str, action: str, who: str, profile: str) -> str:
    if _DENIED.fullmatch(code):
        if who == "deployer":
            return (f"the profile \"{profile}\" may not do {action}. See what the grant lacks: {command('check-grant')}. "
                    f"When the grant was never made, the owner makes it: {command('stack grant')} (X-01)")
        return f"your admin profile \"{profile}\" may not do {action}. Use a profile with administrator rights in the settings file"
    if _EXPIRED.fullmatch(code):
        return f"the sign-in of the profile \"{profile}\" has expired. Sign in again (aws sso login --profile \"{profile}\") and repeat the command"
    if _KEY.fullmatch(code):
        return f"AWS does not know the access key of the profile \"{profile}\". Enter it again: aws configure --profile \"{profile}\""
    if _NO_PROFILE.fullmatch(code):
        return (f"there is no complete profile \"{profile}\" on this computer. Make it: aws configure --profile \"{profile}\" - or, when you sign in "
                f"to AWS in the browser: aws configure sso --profile \"{profile}\"")
    if _NO_NETWORK.fullmatch(code):
        return "AWS cannot be reached from this computer. Check the internet connection and repeat the command"
    if _BUSY.fullmatch(code):
        return f"AWS was too busy for {action}. Wait a minute and repeat the command"
    if "LimitExceeded" in code or "QuotaExceeded" in code:
        return f"a limit of the account stops {action} ({code}). Ask for more in the AWS console under Service Quotas, then repeat the command"
    return f"AWS refused {action} with the code {code}{f': {one_line(detail)}' if detail else ''}. Keep this line for the person who helps you"


# --------------------------------------------------------------------------- what every command needs


_MAIL = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*(?=@[A-Za-z0-9-]+\.)")


def mask(text: str, *, keep: Sequence[str] = ()) -> str:
    """No mail address leaves the tool whole: the first letter and the domain are enough to recognise it. ``keep`` are the folders
    that the owner copies from the screen."""
    folders = [re.escape(one) for one in sorted(keep, key=len, reverse=True)]
    return re.sub("|".join([*folders, _MAIL.pattern]), lambda found: f"{found[1]}***" if found[1] else found[0], text)


def one_line(text: str) -> str:
    return " ".join(text.split())[:400]


def command(text: str) -> str:
    """A command of this tool as the owner types it, in the root of the repository."""
    python = r".venv\Scripts\python.exe" if os.name == "nt" else ".venv/bin/python"
    return f"{python} -m deploy.aws {text}"


class Program(NamedTuple):
    title: str
    what_for: str
    link: str


PROGRAMS: Final = {
    "aws": Program("AWS CLI version 2", "open the session on the host", "https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html"),
    "session-manager-plugin": Program("Session Manager plugin", "open the session on the host",
                                      "https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html"),
    "docker": Program("Docker Desktop", "make and change the encrypted file", "https://docs.docker.com/desktop/"),
    "git": Program("Git", "pack exactly the files of one commit", "https://git-scm.com/downloads"),
}


@dataclass
class App:
    """The computer around a command. The tests give their own; nothing else of the tool touches the outside."""

    root: Path = ROOT
    home: Path = field(default_factory=Path.home)
    connect: Callable[[str, str], Callable[[str], Any]] = connect
    runner: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run
    which: Callable[[str], str | None] = shutil.which
    sleep: Callable[[float], None] = time.sleep
    out: Callable[[str], None] = print
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    resolve: Callable[[str], Sequence[str]] = lambda name: socket.gethostbyname_ex(name)[2]
    memo: dict[str, Any] = field(default_factory=dict)      # what a command has read once already
    _settings: Settings | None = None
    _signed_in: dict[str, tuple[str, Callable[[str], Any]]] = field(default_factory=dict)
    _no_sign_in: dict[str, Stop] = field(default_factory=dict)

    @property
    def folder(self) -> Path:
        """``~/solace-release``, beside the results of the release gate and outside the repository."""
        return self.home / DEFAULT_OUT.name

    @property
    def settings(self) -> Settings:
        from deploy.aws import settings

        if self._settings is None:
            self._settings = settings.load(settings.path(self))
        return self._settings

    def say(self, text: str = "") -> None:
        self.out(mask(text, keep=(str(self.home), str(self.root))).encode("ascii", "replace").decode("ascii"))

    def program(self, name: str) -> str:
        found = self.which(name)
        if not found:
            title, what_for, link = PROGRAMS[name]
            raise Stop(f"{title} is missing on this computer. It is needed to {what_for}. Install it from {link}, open a new "
                       "window and repeat the command")
        return found

    def run(self, argv: Sequence[str], *, data: bytes | None = None, capture: bool = True, timeout: float | None = None,
            ) -> subprocess.CompletedProcess[bytes]:
        """Start a program without a shell. ``data`` goes through a pipe and is never part of an error."""
        options: dict[str, Any] = {"cwd": str(self.root), "check": False}
        if data is not None:
            options["input"] = data
        if capture:
            options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        try:
            return self.runner([str(part) for part in argv], **options)
        except (OSError, subprocess.SubprocessError) as error:
            raise Stop(f"{Path(argv[0]).stem} could not be started or did not end ({type(error).__name__})") from None

    def aws(self, who: str, *, writes: bool = False) -> Clients:
        """The clients of the ``who`` profile, after AWS has said that it is the right account and the right user."""
        if who in self._no_sign_in:
            raise self._no_sign_in[who]
        if who not in self._signed_in:
            try:
                self._signed_in[who] = self._sign_in(who)
            except Stop as stop:
                self._no_sign_in[who] = stop
                raise
        name, make = self._signed_in[who]
        return Clients(who, name, make, writes=writes)

    def _sign_in(self, who: str) -> tuple[str, Callable[[str], Any]]:
        name = self.settings.need(f"{who}_profile")[0]
        if who == "admin":
            self.say(f"This step uses your admin profile \"{name}\".")
        make = self.connect(who, name)
        caller = Clients(who, name, make)
        identity = caller.sts.get_caller_identity()
        if identity.get("Account") != ACCOUNT:
            raise Stop(f"the profile \"{name}\" belongs to another AWS account than {ACCOUNT}. Nothing was changed. "
                       "Put the right profile into the settings file")
        is_deployer = identity.get("Arn") == f"arn:aws:iam::{ACCOUNT}:user/{DEPLOYER_USER}"
        if who == "deployer" and not is_deployer:
            raise Stop(f"the profile \"{name}\" is not the user {DEPLOYER_USER}. Correct deployer_profile in the settings file")
        if who == "admin" and is_deployer:
            raise Stop(f"the profile \"{name}\" is the user {DEPLOYER_USER}, and this step needs an administrator. "
                       "Correct admin_profile in the settings file")
        return name, make

    def show_calls(self, who: str, calls: Sequence[tuple[str, str]], *, stack: str = "", along: Sequence[tuple[str, str]] = ()) -> None:
        """The dry run: what a command would ask AWS, word for word from the list. It asks nothing. ``along`` are the reads that check
        something first or wait for an end."""
        profile = self.settings.need(f"{who}_profile")[0]
        self.say(f"Dry run, nothing was called. With your {who} profile \"{profile}\" the command would do, after sts:GetCallerIdentity has "
                 "said whose profile it is:")
        for client, operation in calls:
            call = _INDEX[who, client, operation]
            own = [grant for grant in call.grants if client == "cfn" and f":stack/{stack}/" in grant[1]]
            for action, resource, _ in (own or call.grants)[:1]:
                self.say(f"  {'changes' if call.writes else 'reads  '}  {action}  {resource}")
        if along:
            self.say(f"  and reads, to check and to wait: {', '.join(_INDEX[who, client, operation].grants[0][0] for client, operation in along)}")
