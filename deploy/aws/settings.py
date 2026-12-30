"""The owner's settings file, ``~/solace-release/owner-settings.yaml`` (WS-03.F9).

One flat YAML file outside the repository, without any secret. Each wrong line is named with its number and what is expected;
what stands in the line is never shown, because somebody could have written a password there. An empty value is no error:
the command that needs it says so.
"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

import yaml

from deploy.aws.calls import AWS_DIR, Stop, command

if TYPE_CHECKING:
    from deploy.aws.calls import App

NAME: Final = "owner-settings.yaml"
EXAMPLE: Final = f"{AWS_DIR}/owner-settings.example.yaml"

_DOMAIN = r"([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}"
_MAIL = rf"[A-Za-z0-9._%+-]+@{_DOMAIN}"
# the profile reaches the AWS CLI as an argument: it never begins with a dash. Without an @, because the tool prints commands with
# this name, and a name like a mail address would be masked in them
_PROFILE = r"[A-Za-z0-9_][A-Za-z0-9_.+/ -]{0,63}"
_ARN = r"arn:aws:bedrock:[a-z0-9-]*:[0-9]*:(foundation-model|inference-profile|application-inference-profile)/[A-Za-z0-9._:-]+"


class Key(NamedTuple):
    name: str
    pattern: str
    expected: str
    many: bool = False


_AN_ADDRESS = "one mail address: a name, an @ and a domain in small letters"
#: in the order of the example. No pattern lets a line end, a quote or a $ through: the values also go into an env file.
KEYS: Final = (
    Key("admin_profile", _PROFILE, "the name of an AWS profile without an @, for example owner-admin"),
    Key("deployer_profile", _PROFILE, "the name of an AWS profile without an @, for example medcodex-local"),
    Key("environment", "staging|production", "staging or production"),
    Key("domain", _DOMAIN, "an internet address in small letters without https://, for example app.example.com"),
    Key("hosted_zone_id", r"Z[A-Z0-9]{1,31}", "a Route 53 zone id, which begins with Z, or nothing"),
    Key("subnet_id", r"subnet-[0-9a-f]{8,17}", "a subnet id, which begins with subnet-"),
    Key("instance_type", r"m5\.xlarge|m5\.2xlarge|t3\.xlarge|t3\.2xlarge",
        "m5.xlarge, m5.2xlarge, t3.xlarge or t3.2xlarge (m5.large has too little memory for the product)"),
    Key("on_call_email", _MAIL, _AN_ADDRESS),
    Key("certificate_email", _MAIL, _AN_ADDRESS),
    Key("crisis_mail_from", _MAIL, _AN_ADDRESS),
    Key("fallback_oncall_email", _MAIL, _AN_ADDRESS),
    Key("alert_mail_to", _MAIL, _AN_ADDRESS),
    Key("alert_mail_from", _MAIL, _AN_ADDRESS),
    Key("alert_relay", rf"(?!email-smtp\.)(?!.*\.amazonaws\.com:){_DOMAIN}:(587|2587|465)",
        "a mail server and its port 587, 2587 or 465, for example smtp.example.com:587, and not Amazon SES (D-12)"),
    Key("alert_relay_user", r"[A-Za-z0-9._%+@=-]+", "a login name without spaces, or nothing"),
    Key("bedrock_model_id", r"[A-Za-z0-9._:-]+", "a model id that the command models has shown"),
    Key("bedrock_model_arns", _ARN, "a list of values that begin with arn:aws:bedrock, as the command models shows them", many=True),
    Key("bedrock_effort", "low|medium|high|xhigh|max", "low, medium, high, xhigh or max, or nothing"),
    Key("llm_for_real_users", "true|false", "true or false"),
    Key("encryption_key_id", r"[A-Za-z0-9_-]{1,32}", "the name of a key, for example k1"),
    Key("web_origins", rf"https://(?!localhost){_DOMAIN}(:[0-9]+)?", "a list of addresses that begin with https://, for example "
        "https://app.example.com", many=True),
    Key("monthly_budget_usd", "[1-9][0-9]{0,5}", "a whole number of US dollars, for example 200"),
)
_BY_NAME: Final = {key.name: key for key in KEYS}
_SECRET_NAME = re.compile(r"password|passwd|secret|token|api_?key|access_?key|private|credential|dsn", re.I)
_SECRET_VALUE = re.compile(r"\b(AKIA|ASIA)[A-Z0-9]{16}\b|AGE-SECRET-[K]EY-|PRIVATE KEY-----")


class Empty(Stop):
    """Values that a step needs and the file does not have. ``short`` is the same in a few words."""

    def __init__(self, text: str, short: str) -> None:
        super().__init__(text)
        self.short = short


class Settings:
    """The checked values by name: a text, or a tuple of texts. An empty one is ``""`` or ``()``."""

    def __init__(self, values: dict[str, str | tuple[str, ...]], lines: dict[str, int], source: Path) -> None:
        self._values, self._lines, self.source = values, lines, source

    def __getitem__(self, name: str) -> str | tuple[str, ...]:
        return self._values[name]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Settings) and other._values == self._values

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:      # no address of the owner in a message or a report
        return f"Settings({len(self._values)} values)"

    def text(self, name: str) -> str:
        value = self._values[name]
        return ",".join(value) if isinstance(value, tuple) else value

    def need(self, *names: str) -> list[str]:
        """The values as texts. ``Stop`` names each one that is still empty."""
        empty = [name for name in names if not self._values[name]]
        if empty:
            raise Empty("\n".join([f"the settings file {self.source} is not complete for this step:",
                                   *(f"  {self._where(name)}: {name} is empty; expected: {_BY_NAME[name].expected}" for name in empty)]),
                        f"still empty in the settings file: {', '.join(f'{self._where(name)} {name}' for name in empty)}")
        return [self.text(name) for name in names]

    def _where(self, name: str) -> str:
        return f"line {self._lines[name]}" if name in self._lines else "no line for"


def path(app: App) -> Path:
    return app.folder / NAME


def init(app: App) -> int:
    """Copy the example into the owner's folder. A file that is there stays as it is."""
    target = path(app)
    if target.exists():
        app.say(f"Your settings file is there already and was not changed: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
            handle.write((app.root / EXAMPLE).read_text(encoding="utf-8"))
        app.say(f"Your settings file is new: {target}")
    app.say("Next: open it with an editor, for example with: notepad \"" + str(target) + "\"")
    app.say(f"Fill it in line by line, then look at what is still missing: {command('preflight')}")
    return 0


def load(source: Path) -> Settings:
    """Read and check the file. ``Stop`` names every wrong line."""
    try:
        text = source.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise Stop(f"there is no settings file {source}. Make it: {command('init')}") from None
    except (OSError, UnicodeError) as error:
        raise Stop(f"the settings file {source} cannot be read ({type(error).__name__}). Save it as plain text (UTF-8)") from None
    values: dict[str, str | tuple[str, ...]] = {key.name: () if key.many else "" for key in KEYS}
    lines: dict[str, int] = {}
    wrong: list[str] = []
    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None) or getattr(error, "context_mark", None)
        number = min(mark.line + 1, len(text.splitlines())) if mark else 1
        raise _wrong(source, [f"line {number}: cannot be read; expected a line like name: value, without tabs"]) from None
    if root is not None and not isinstance(root, yaml.MappingNode):
        raise _wrong(source, ["line 1: expected lines like name: value"])
    for name_node, value_node in root.value if root is not None else []:
        number = name_node.start_mark.line + 1
        name = str(name_node.value) if isinstance(name_node, yaml.ScalarNode) else "?"
        if problem := _problem(name, value_node, lines):
            key = _BY_NAME.get(name)
            bad = [item for item in _items(value_node) if key and not _fits(key, item)] if name not in lines else []
            wrong.append(f"line {bad[0].start_mark.line + 1 if bad else number}: {problem}")
            continue
        lines[name] = number
        given = _values(value_node)
        values[name] = tuple(given) if _BY_NAME[name].many else "".join(given)
    domain, sender = str(values["domain"]), str(values["crisis_mail_from"])
    if not wrong and domain and sender and not f".{sender.partition('@')[2]}".endswith(f".{domain}"):
        wrong.append(f"line {lines['crisis_mail_from']}: crisis_mail_from must be an address in the domain of line {lines['domain']}, "
                     "because Amazon SES sends for that domain only")
    if wrong:
        raise _wrong(source, wrong)
    return Settings(values, lines, source)


def _wrong(source: Path, lines: Sequence[str]) -> Stop:
    return Stop("\n".join([f"the settings file {source} has to be corrected:", *(f"  {line}" for line in lines)]))


def _items(node: yaml.Node) -> list[yaml.Node]:
    """The parts of a value: one, or each of a list. An empty one does not count."""
    items = node.value if isinstance(node, yaml.SequenceNode) else [node]
    return [item for item in items if not (isinstance(item, yaml.ScalarNode) and item.value in ("", "~", "null"))]


def _values(node: yaml.Node) -> list[str]:
    return [str(item.value) for item in _items(node)]


def _fits(key: Key, item: yaml.Node) -> bool:
    return isinstance(item, yaml.ScalarNode) and re.fullmatch(key.pattern, str(item.value)) is not None


def _problem(name: str, node: yaml.Node, seen: dict[str, int]) -> str | None:
    """What is wrong with one line, without a word of what stands in it."""
    if name not in _BY_NAME:
        shown = name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,39}", name) else "this name"
        if _SECRET_NAME.search(name):
            return f"{shown} looks like a secret. Secrets go into the encrypted file only ({command('secrets-shell')}); remove the line"
        return f"{shown}: there is no such setting; expected one of the names of {EXAMPLE}"
    if name in seen:
        return f"{name} is there twice (also in line {seen[name]}); keep one"
    key = _BY_NAME[name]
    if any(_SECRET_VALUE.search(value) for value in _values(node)):
        return f"{name} holds something that looks like a secret; remove it, and make a new one if anybody saw this file"
    if (isinstance(node, yaml.SequenceNode) and not key.many) or not all(_fits(key, item) for item in _items(node)):
        return f"{name}: expected {key.expected}"
    return None
