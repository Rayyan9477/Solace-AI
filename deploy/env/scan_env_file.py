"""Find secret values in an env file by name, and empty them in place (D-07, WS-03.7).

    python -m deploy.env.scan_env_file PATH            # exit 1 and the names when a secret holds a value
    python -m deploy.env.scan_env_file PATH --blank    # empties exactly those values, then exit 0

For the owner's rotation of the keys in a working-tree ``.env`` (docs/runbooks/secrets.md) and for the strict
settings file, which may hold no secret. A name counts as a secret when it is a secret of
deploy/env/env-contract.yaml (container name or source), a retired or static AWS name below, or ends in one of
``SECRET_SUFFIXES``; letter case does not matter. ``NAME_FILE`` names a file and is no secret. A private key in PEM
form counts under any name.

The file is read as compose reads it: ``NAME=value`` or ``NAME: value``, an optional ``export``, quotes (a quoted
value may span lines); an unquoted value may start with ``#``. An assignment inside a comment counts too, because a
key that somebody commented out is still a key. In doubt a value is reported, for example a note behind an empty one.

"no secret holds a value" is the proof that a rotation is complete, so a line that cannot be read as an assignment
(a quote that never closes, a PEM block without its own END line, the rest of a value that spans lines without quotes,
a bare word) is reported by its number, is never rewritten, and keeps the exit code at 1. A value that has no end of
its own never takes the end of a later one: the lines in between are settings, and ``--blank`` keeps them. Free text in a comment is not judged.
A setting whose value still holds ``REPLACE_AT_DEPLOY``, the mark of a value that the operator must choose (for example
``BEDROCK_MODEL_ID``), is reported by name and keeps the exit code at 1; ``--blank`` never empties it.
No value is ever printed, logged, returned or put into an error message.

Exit codes: 0 no secret value left; 1 at least one, a line to check by hand or a placeholder; 2 the file cannot be read
or written.
"""
from __future__ import annotations

import argparse
import os
import re
import secrets
import shutil
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from deploy.env.registry import DENIED_NAMES, EnvVar, load_registry

SECRET_SUFFIXES = ("_API_KEY", "_SECRET", "_SECRET_KEY", "_TOKEN", "_PASSWORD", "_DSN")
# names older env files use, and the static AWS credentials (AWS_PROFILE is only a name)
LEGACY_SECRET_NAMES = frozenset({"SECRET_KEY", "JWT_SECRET_KEY", "FIELD_ENCRYPTION_KEY", "ENCRYPTION_KEY", "GRAFANA_PASSWORD",
                                 "PASSWORD"}) | (DENIED_NAMES - {"AWS_PROFILE"})

PLACEHOLDER = "REPLACE_AT_DEPLOY"

_LINE = re.compile(r"^(?P<head>\ufeff?[ \t]*(?:export[ \t]+)?(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)[ \t]*[=:])(?P<rest>.*)$", re.S)
# an assignment inside a comment: NAME=anything, or NAME: one word (NAME: several words is prose)
_COMMENTED = re.compile(r"""(?<![A-Za-z0-9_.-])(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)[ \t]*(?:=(?=[ \t]*\S)|:(?=[ \t]*(?:["'].*|\S+)[ \t]*$))""")
_PEM_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PEM_END = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY-----")
# what may stand on the lines between the two, each perhaps in a comment: base64, dots for a part left out, and the
# headers of an encrypted key. Anything else is a line of its own.
_PEM_BODY = re.compile(r"[ \t#]*(?:[A-Za-z0-9+/]*|\.+|(?:Proc-Type|DEK-Info):.*)[ \t]*")
_PEM_LAST = re.compile(r"[ \t#]*[A-Za-z0-9+/]*={0,2}[ \t]*")  # only the last one is padded; before it NAME= is a setting


@dataclass(frozen=True)
class _Entry:
    name: str
    start: int  # the value's span in the text, without the line ending
    end: int
    commented: bool = False


@dataclass(frozen=True)
class _Scan:
    found: list[_Entry]
    unclear: list[int]  # the numbers of the lines to check by hand
    placeholders: list[str]  # the settings whose value nobody has chosen yet


def _closing_quote(text: str, start: int, quote: str) -> int:
    """The index of the quote that closes the one before ``start``, or -1."""
    at = start
    while at < len(text):
        if text[at] == "\\" and quote == '"':
            at += 2
            continue
        if text[at] == quote:
            return at
        at += 1
    return -1


def _line_end(text: str, at: int) -> tuple[int, int]:
    """Where the line that holds ``at`` ends, without and with its line ending."""
    stop = text.find("\n", at)
    if stop < 0:
        return len(text), len(text)
    return stop - (text[at:stop].endswith("\r")), stop + 1


def _is_secret(name: str, names: frozenset[str]) -> bool:
    # as it stands too: a NAME.<service> source of the registry has a lower-case part
    return name in names or name.upper() in names or name.upper().endswith(SECRET_SUFFIXES)


def _is_pem_body(body: str) -> bool:
    """Whether ``body``, from the BEGIN line to the END mark, holds the lines of one key only."""
    lines = body.splitlines()[1:]  # not the rest of the BEGIN line
    if lines and not lines[-1].strip(" \t#"):
        lines.pop()  # what stands before the END mark on its own line
    return all(_PEM_BODY.fullmatch(line) for line in lines[:-1]) and all(
        _PEM_BODY.fullmatch(line) or _PEM_LAST.fullmatch(line) for line in lines[-1:])


def _opens_or_comments(line: str) -> bool:
    """Whether the quote at the end of ``line`` is another value's opening quote or stands in a comment."""
    match = _LINE.match(line)
    return line.lstrip().startswith("#") or (match is not None and match["rest"].strip() in ("'", '"'))


def _value_end(text: str, start: int, end: int, *, commented: bool) -> tuple[int, int, int] | None:
    """The value that starts on ``start``'s line, which ends at ``end``: the end of its last line, that line's next
    line, and where the rest behind a quoted value begins. None when the value is not closed."""
    here = _line_end(text, start)[1]
    value = text[start:end].strip()
    if value[:1] in ("'", '"') and not (commented and _PEM_BEGIN.search(value)):
        opening = text.index(value[0], start)
        closing = _closing_quote(text, opening + 1, value[0])
        if 0 <= closing < end:
            return end, here, closing + 1
        if closing < 0 or commented or _opens_or_comments(text[text.rindex("\n", 0, closing) + 1:closing + 1]):
            return None
        end, after = _line_end(text, closing)
        rest = text[closing + 1:end].strip()
        # more text behind the quote: it belongs to another line, whose settings must not be lost
        return None if rest and not rest.startswith("#") else (end, after, closing + 1)
    if (begin := _PEM_BEGIN.search(text, start, end)) is None:
        return end, here, start
    closing_line = _PEM_END.search(text, begin.end())
    if closing_line is None or not _is_pem_body(text[begin.end():closing_line.start()]):
        return None
    end, after = _line_end(text, closing_line.end())
    return end, after, end


def _scan(text: str, registry: Iterable[EnvVar] | None) -> _Scan:
    rows = load_registry() if registry is None else registry
    names = LEGACY_SECRET_NAMES | {name for row in rows if row.secret for name in (row.name, row.source) if name}
    found: list[_Entry] = []
    unclear: list[int] = []
    placeholders: list[str] = []
    at, number = 0, 0
    while at < len(text):
        number += 1
        end, after = _line_end(text, at)
        line = text[at:end]
        rest = at  # where a comment on this line may begin
        if (match := _LINE.match(line)) is not None:
            start = at + match.end("head")
            span = _value_end(text, start, end, commented=False)
            if span is None:
                unclear.append(number)
                at = after
                continue
            end, after, rest = span
            value = text[start:end].strip()
            if _is_secret(match["name"], names) or _PEM_BEGIN.search(value):
                if value and not (value[0] in "'\"" and value[-1] == value[0] and not value[1:-1].strip()):
                    found.append(_Entry(match["name"], start, end))
                rest = end
            elif value and not value.strip("="):  # the padding of a base64 line, not an assignment
                unclear.append(number)
            elif PLACEHOLDER in value.split(" #", 1)[0]:
                placeholders.append(match["name"])
        elif line.strip("\ufeff \t") and not line.lstrip("\ufeff \t").startswith("#"):
            unclear.append(number)
            rest = end
        if (hash_at := text.find("#", rest, end)) >= 0:
            comment = next((m for m in _COMMENTED.finditer(text, hash_at + 1, end)
                            if _is_secret(m["name"], names) or _PEM_BEGIN.match(text[m.end():end].strip(" \t'\""))), None)
            span = _value_end(text, comment.end(), end, commented=True) if comment else None
            if comment and span:
                end, after, _ = span
                if text[comment.end():end].strip(" \t'\""):
                    found.append(_Entry(comment["name"], comment.end(), end, commented=True))
            elif comment or _PEM_BEGIN.search(text, hash_at, end):
                unclear.append(number)
        number += text.count("\n", at, after) - (1 if after > at and text[after - 1] == "\n" else 0)
        at = after
    return _Scan(found, unclear, placeholders)


def _read(path: Path) -> str:
    # surrogateescape: a byte that is not UTF-8 survives the rewrite and never raises an error that shows it
    return path.read_bytes().decode("utf-8", "surrogateescape")


def secret_names_in_env_file(path: Path, registry: Iterable[EnvVar] | None = None) -> list[str]:
    """The names, in file order, of the variables of ``path`` that are secrets and hold a value.

    An empty list alone does not prove that the file is clean: ``unclear_lines_in_env_file`` must be empty too.
    """
    return list(dict.fromkeys(e.name for e in _scan(_read(Path(path)), registry).found))


def unclear_lines_in_env_file(path: Path, registry: Iterable[EnvVar] | None = None) -> list[int]:
    """The numbers of the lines of ``path`` that a person must check, because they may hold a part of a value."""
    return _scan(_read(Path(path)), registry).unclear


def blank_secrets(path: Path, registry: Iterable[EnvVar] | None = None) -> list[str]:
    """Empty the value of every secret in ``path`` (one atomic replace, same mode) and return the names.

    An unclear line stays as it is, so that the next scan still reports it."""
    path = Path(path).resolve()  # a symlink stays one: its target is rewritten
    text = _read(path)
    found = _scan(text, registry).found
    if not found:
        return []
    for entry in reversed(found):
        text = text[:entry.start] + text[entry.end:]
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8", "surrogateescape"))
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return list(dict.fromkeys(e.name for e in found))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deploy.env.scan_env_file", description=__doc__.split("\n")[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--blank", action="store_true", help="empty the listed values in place")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    try:
        emptied = blank_secrets(args.path) if args.blank else []
        left = _scan(_read(args.path), None)
    except OSError as exc:
        print(f"scan_env_file: cannot process {args.path}: {type(exc).__name__}", file=sys.stderr)
        return 2
    for name in emptied:
        print(f"{name}: emptied")
    for name, commented in dict.fromkeys((e.name, e.commented) for e in left.found):
        print(f"{name}: holds a value{' in a comment' if commented else ''}")
    for number in left.unclear:
        print(f"line {number}: cannot be read as NAME=value and may hold a part of a secret; check it by hand")
    for name in dict.fromkeys(left.placeholders):
        print(f"{name}: still holds the placeholder {PLACEHOLDER}; choose the value")
    if not (emptied or left.found or left.unclear or left.placeholders):
        print("no secret holds a value")
    return 1 if left.found or left.unclear or left.placeholders else 0


if __name__ == "__main__":
    raise SystemExit(main())
