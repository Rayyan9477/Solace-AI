"""Render the secrets of a strict environment from its SOPS file (D-07, MVP-348, WS-03.8).

    python -m deploy.render_secrets --env {staging,production} --sops-file F --out DIR    # needs SOPS_AGE_KEY_FILE
    python -m deploy.render_secrets --check --env E --sops-file F                         # needs no key

The first form decrypts ``F`` with the pinned ``sops`` and writes ``DIR``, the ``SOLACE_SECRETS_DIR`` of
docker-compose.prod.yml: one file per secret of deploy/env/env-contract.yaml, mode 0400, owned by the uid that reads
it. As root on Linux, ``DIR`` must be on a tmpfs, so no plaintext reaches a disk. It is all or nothing: on any error
the directory of the last render stays as it is.

- A required secret that is missing or blank stops the render. An optional one that is absent becomes an empty file,
  because compose cannot mount a file that does not exist; empty keeps the feature behind it off.
- The URLs that hold a password (``derive`` in the registry) are built here; nobody supplies them.
- The Postgres TLS files come from ``python -m scripts.db.gen_certs --out DIR``, not from SOPS. A render carries the
  ones it finds over, and drops every other file.

``--check`` reads the encrypted file without decrypting it: names that are missing or unknown, values in plaintext and
a missing age recipient. Run it before you ship a file.

Both print names and counts only, never a value or the output of sops. Exit codes: 0 done; 1 refused or failed; 2 bad
arguments. Runbook: docs/runbooks/secrets.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import yaml

from deploy.env.registry import (
    EnvVar,
    derive_secrets,
    file_secret_sources,
    load_registry,
    secret_file_owner,
    sources,
    template_sources,
)

STRICT_ENVIRONMENTS = ("staging", "production")
TOOLS_PATH = Path(__file__).with_name("sops") / "tools.json"
KEY_FILE_VARIABLE = "SOPS_AGE_KEY_FILE"
SOPS_TIMEOUT_SECONDS = 60
MOUNTINFO = Path("/proc/self/mountinfo")

# written into the same directory by scripts/db/gen_certs.py
TLS_KEY_FILE = "server.key"
TLS_FILES = ("postgres-ca.crt", "server.crt", TLS_KEY_FILE)

_ENCRYPTED = re.compile(r"ENC\[AES256_GCM,data:[^,\]]+,iv:[^,\]]+,tag:[^,\]]+,type:(?P<type>[a-z]+)\]")
_URL_SAFE = re.compile(r"[A-Za-z0-9._~-]+")


class SecretMissingError(RuntimeError):
    """Required secrets (``names``) have no value."""

    def __init__(self, names: Iterable[str]) -> None:
        self.names = list(names)
        super().__init__(f"no value for the required secrets: {', '.join(self.names)}")


class SecretDecryptError(RuntimeError):
    """The SOPS file could not be decrypted. The message names the step, never what sops printed."""


class SecretRenderError(RuntimeError):
    """The secrets directory could not be written; the previous one is untouched."""


class SecretSource(Protocol):
    def get(self, name: str) -> str | None:
        """The value of ``name``, or None when the source does not hold it."""


class DictSource:
    """Values that are already in memory."""

    def __init__(self, mapping: Mapping[str, str]) -> None:
        self._mapping = mapping

    def get(self, name: str) -> str | None:
        return self._mapping.get(name)


class SopsFileSource:
    """The values of one SOPS file, decrypted once, on the first ``get``, with the pinned sops and an age key file."""

    def __init__(self, path: Path, *, sops_cmd: Sequence[str] = ("sops",), age_key_file: Path | None = None,
                 tools: Path = TOOLS_PATH) -> None:
        self._path = Path(path)
        self._sops = list(sops_cmd)
        self._key_file = age_key_file
        self._tools = tools
        self._values: dict[str, str] | None = None

    def get(self, name: str) -> str | None:
        if self._values is None:
            self._values = self._decrypt()
        return self._values.get(name)

    def _checked_key_file(self) -> Path:
        given = self._key_file or os.environ.get(KEY_FILE_VARIABLE)
        if not given:
            raise SecretDecryptError(f"{KEY_FILE_VARIABLE} does not name the age key file")
        path = Path(given)
        if not path.is_file():
            raise SecretDecryptError(f"the age key file of {KEY_FILE_VARIABLE} does not exist")
        if os.name == "posix" and path.stat().st_mode & 0o077:
            raise SecretDecryptError("the permissions of the age key file let other users in; use mode 0400")
        return path

    def _run(self, step: str, key_file: Path, *args: str) -> str:
        env = {"PATH": os.environ.get("PATH", os.defpath), KEY_FILE_VARIABLE: str(key_file)}
        try:
            # S603: the sops command with fixed arguments and the operator's own file, no shell
            proc = subprocess.run([*self._sops, *args], env=env, stdin=subprocess.DEVNULL, capture_output=True,  # noqa: S603
                                  text=True, encoding="utf-8", timeout=SOPS_TIMEOUT_SECONDS, check=False)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise SecretDecryptError(f"{step} failed: {type(exc).__name__}") from None
        if proc.returncode != 0:
            raise SecretDecryptError(f"{step} failed: sops exited {proc.returncode}")
        return proc.stdout

    def _decrypt(self) -> dict[str, str]:
        key_file = self._checked_key_file()
        pinned = json.loads(self._tools.read_text(encoding="utf-8"))["sops"]["version"]
        first_line = self._run("reading the sops version", key_file, "--version").partition("\n")[0].split()
        if first_line[:2] != ["sops", pinned]:
            raise SecretDecryptError(f"the sops version is not the pinned {pinned}; use the solace/sops-tools image")
        step = f"decrypting {self._path.name}"
        output = self._run(step, key_file, "--decrypt", "--output-type", "json", str(self._path))
        try:
            document = json.loads(output)
        except ValueError:
            raise SecretDecryptError(f"{step} failed: the result is not JSON") from None
        if not isinstance(document, dict):
            raise SecretDecryptError(f"{step} failed: the file is not a mapping of names to values")
        document.pop("sops", None)
        wrong = sorted(name for name, value in document.items() if not isinstance(value, str))
        if wrong:
            raise SecretDecryptError(f"{step} failed: not a text value (put it in quotes): {', '.join(wrong)}")
        return document


@dataclass
class RenderReport:
    """What a render wrote, by name: ``names`` from the source (``empty`` among them), ``derived`` built from those,
    ``kept`` TLS files of the previous directory."""

    names: list[str]
    derived: list[str]
    out_dir: Path
    owners: dict[str, int]
    empty: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)


def _running_as_root_on_linux() -> bool:
    return sys.platform.startswith("linux") and os.geteuid() == 0


def _filesystem_type(path: Path) -> str:
    """The type of the file system that holds ``path``, or "" when the platform does not tell."""
    try:
        lines = MOUNTINFO.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        return ""
    wanted = Path(path).resolve()
    best, found = -1, ""
    for line in lines:
        before, _, after = line.partition(" - ")
        fields, kind = before.split(), after.split()
        if len(fields) < 5 or not kind:
            continue
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]))
        depth = len(mount.parts)
        if (wanted == mount or mount in wanted.parents) and depth >= best:   # of two mounts on one point the later one counts
            best, found = depth, kind[0]
    return found


def _collect(rows: list[EnvVar], source: SecretSource) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """The content of every file: the supplied ones, the derived ones, and the names that stay empty."""
    strict = sources(rows, "strict")
    given: dict[str, str] = {}
    missing: list[str] = []
    for name in file_secret_sources(rows, "strict"):
        value = source.get(name)
        if value is None or not value.strip():
            value = ""
            if any(row.required_in_strict for row in strict[name]):
                missing.append(name)
        given[name] = value
    if missing:
        raise SecretMissingError(missing)
    derived = derive_secrets(rows, given, "strict")
    parts = {part for name in derived for part in template_sources(name, strict[name][0].derive or "")}
    unsafe = sorted(part for part in parts if not _URL_SAFE.fullmatch(given[part]))
    if unsafe:
        raise SecretRenderError(f"not URL-safe, but part of a URL (use letters, digits, - and _): {', '.join(unsafe)}")
    return given, derived, [name for name, value in given.items() if not value]


def _write(path: Path, data: bytes, owner: int | None) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o400)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    if owner is not None:
        os.chown(path, owner, owner)


def _carry_over(previous: Path, new: Path, *, own: bool) -> list[str]:
    """Copy the TLS files of the previous directory with their modes; the private key becomes 0400."""
    kept = []
    for name in TLS_FILES:
        old = previous / name
        if old.is_symlink() or not old.is_file():
            continue
        _write(new / name, old.read_bytes(), 0 if own else None)
        os.chmod(new / name, 0o400 if name == TLS_KEY_FILE else old.stat().st_mode & 0o777)
        kept.append(name)
    return kept


def _swap(new: Path, out: Path) -> None:
    """Put ``new`` in the place of ``out``; the old directory comes back when that fails."""
    if not out.exists():
        os.rename(new, out)
        return
    aside = out.with_name(f"{out.name}.old-{secrets.token_hex(4)}")
    os.rename(out, aside)
    try:
        os.rename(new, out)
    except OSError:
        os.rename(aside, out)
        raise


def _remove_leftovers(out: Path) -> None:
    """The old directory, and what a killed render left next to it: all of them hold plaintext secrets."""
    pattern = re.compile(re.escape(out.name) + r"\.(?:tmp|old)-[0-9a-f]{8}")
    for path in out.parent.iterdir():
        if pattern.fullmatch(path.name):
            shutil.rmtree(path)


def render(environment: str, out_dir: Path, *, source: SecretSource, registry: Iterable[EnvVar] | None = None,
           apply_ownership: bool | None = None, require_tmpfs: bool | None = None) -> RenderReport:
    """Write every secret file of ``environment`` into ``out_dir`` and report the names.

    ``apply_ownership`` (give each file to its reader) and ``require_tmpfs`` default to "running as root on Linux".
    Raises ``ValueError`` for an environment that is not strict, ``SecretMissingError``, ``SecretOwnershipError``,
    ``SecretDecryptError`` and ``SecretRenderError``; after any of them ``out_dir`` is what it was before.
    """
    if environment not in STRICT_ENVIRONMENTS:
        raise ValueError(f"the environment must be one of {', '.join(STRICT_ENVIRONMENTS)}")
    own = _running_as_root_on_linux() if apply_ownership is None else apply_ownership
    tmpfs = _running_as_root_on_linux() if require_tmpfs is None else require_tmpfs
    out = Path(os.path.abspath(out_dir))
    if out.is_symlink() or os.path.ismount(out) or (out.exists() and not out.is_dir()):
        raise SecretRenderError(f"{out} must be a plain directory, which a render can replace as a whole")
    if not out.parent.is_dir():
        raise SecretRenderError(f"{out.parent} does not exist")
    if tmpfs and _filesystem_type(out.parent) != "tmpfs":
        raise SecretRenderError(f"{out.parent} is not on a tmpfs; secrets must never reach a disk")

    rows = list(registry) if registry is not None else load_registry()
    given, derived, empty = _collect(rows, source)
    owners = {name: secret_file_owner(rows, name) for name in (*given, *derived)}

    new = out.with_name(f"{out.name}.tmp-{secrets.token_hex(4)}")
    try:
        os.mkdir(new, 0o700)
        for name, value in (given | derived).items():
            _write(new / name, value.encode("utf-8"), owners[name] if own else None)
        kept = _carry_over(out, new, own=own)
        _swap(new, out)
    except (OSError, UnicodeError) as exc:
        shutil.rmtree(new, ignore_errors=True)
        raise SecretRenderError(f"writing {out} failed: {type(exc).__name__}") from None
    except BaseException:
        shutil.rmtree(new, ignore_errors=True)
        raise
    try:
        _remove_leftovers(out)
    except OSError as exc:
        raise SecretRenderError(f"{out} is complete, but an old copy next to it could not be removed: "
                                f"{type(exc).__name__}") from None
    return RenderReport(names=list(given), derived=list(derived), out_dir=out, owners=owners, empty=empty, kept=kept)


def check_encrypted(path: Path, registry: Iterable[EnvVar] | None = None) -> list[str]:
    """What is wrong with the SOPS file at ``path``, by name and without decrypting it; empty when it can be shipped."""
    rows = list(registry) if registry is not None else load_registry()
    strict = sources(rows, "strict")
    supplied = file_secret_sources(rows, "strict")
    try:
        node = yaml.compose(Path(path).read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    except OSError as exc:
        return [f"the file cannot be read: {type(exc).__name__}"]
    except (yaml.YAMLError, UnicodeError, RecursionError):
        return ["the file is not valid YAML"]
    if not isinstance(node, yaml.MappingNode):
        return ["the file is not a mapping of names to values"]

    problems: list[str] = []
    seen: set[str] = set()
    metadata: yaml.Node | None = None
    for key, value in node.value:
        name = key.value if isinstance(key, yaml.ScalarNode) else "?"
        if name in seen:
            problems.append(f"{name}: is there twice")
            continue
        seen.add(name)
        if name == "sops":
            metadata = value
            continue
        text = value.value if isinstance(value, yaml.ScalarNode) else None
        encrypted = _ENCRYPTED.fullmatch(text) if text is not None else None
        required = name in supplied and any(row.required_in_strict for row in strict[name])
        if text == "":
            problems.append(f"{name}: missing, the value is empty" if required else f"{name}: is empty, remove it")
        elif encrypted is None:
            problems.append(f"{name}: is not encrypted")
        elif encrypted["type"] != "str":
            problems.append(f"{name}: is not a text value; quote it")
        if name not in supplied:
            problems.append(f"{name}: is built from other secrets, remove it" if name in strict and strict[name][0].secret
                            else f"{name}: is no secret of a strict environment")
    problems += [f"{name}: missing" for name in supplied
                 if name not in seen and any(row.required_in_strict for row in strict[name])]
    if not _has_age_recipient(metadata):
        problems.append("sops: the file names no age recipient")
    return problems


def _has_age_recipient(metadata: yaml.Node | None) -> bool:
    if metadata is None:
        return False
    try:
        document = yaml.safe_load(yaml.serialize(metadata))
    except (yaml.YAMLError, RecursionError, ValueError):
        return False
    entries = document.get("age") if isinstance(document, dict) else None
    return isinstance(entries, list) and bool(entries) and all(
        isinstance(entry, dict) and str(entry.get("recipient") or "").startswith("age1") for entry in entries)


def _build_source(args: argparse.Namespace) -> SecretSource:
    return SopsFileSource(args.sops_file)


def _belongs_to(path: Path, environment: str) -> bool:
    """``<env>.sops.yaml``, or an earlier version of it, ``history/<env>/<UTC timestamp>.sops.yaml``."""
    return path.name == f"{environment}.sops.yaml" or (
        path.name.endswith(".sops.yaml") and path.parent.name == environment and path.parent.parent.name == "history")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m deploy.render_secrets", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--env", required=True, choices=STRICT_ENVIRONMENTS)
    parser.add_argument("--sops-file", required=True, type=Path, metavar="F", help="deploy/secrets/<env>.sops.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, metavar="DIR", help="the secrets directory, for example /run/secrets/<env>")
    mode.add_argument("--check", action="store_true", help="look for problems without decrypting")
    return parser


def _fail(message: str) -> int:
    print(f"render_secrets: {message}", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse: --help (0) or a usage error (2), already reported
        return exc.code if isinstance(exc.code, int) else 2
    if not _belongs_to(args.sops_file, args.env):
        return _fail(f"{args.sops_file} is not the file of {args.env}: expected {args.env}.sops.yaml")
    if args.check:
        problems = check_encrypted(args.sops_file)
        for problem in problems:
            _fail(problem)
        print(f"render_secrets: {args.sops_file.name}: {len(problems)} problems")
        return 1 if problems else 0
    try:
        report = render(args.env, args.out, source=_build_source(args))
    except (RuntimeError, ValueError, OSError) as exc:
        return _fail(str(exc) if isinstance(exc, RuntimeError | ValueError) else type(exc).__name__)
    print(f"render_secrets: wrote {len(report.owners)} files to {report.out_dir}")
    filled = [name for name in (*report.names, *report.derived) if name not in report.empty]
    for title, names in (("with a value", filled), ("empty, the feature stays off", report.empty), ("kept", report.kept)):
        print(f"  {title}: {', '.join(names) or 'none'}")
    if set(report.kept) != set(TLS_FILES):
        print("  Postgres has no complete TLS files yet: python -m scripts.db.gen_certs (docs/runbooks/secrets.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
