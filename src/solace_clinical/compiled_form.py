"""The compiled form of the crisis lexicon: the format of the file, and patterns made from their code (WS-12.F4).

``re.compile`` parses a pattern and turns the tree into a list of numbers (``re._compiler._code``); ``_sre.compile`` makes
the pattern from that list. For the lexicon the first two take some twenty seconds of processor time and the last a
tenth of a second, so an image keeps the lists. ``lexicon.py`` decides what goes into the file and when it may be used.

The file: a line that names the format, the key (what the file was made from), a SHA-256 checksum over the key and the
rest, and the rest: xz over the number of bytes of code, the code of all patterns and a JSON text. The checksum is
compared before anything else is read. Nothing in it is run when it is read: no pickle, and no ``marshal``, whose
documentation says that it is "not intended to be secure against erroneous or maliciously constructed data".
``_sre.compile`` checks the code it is given (``_validate`` in CPython's ``Modules/_sre/sre.c``: every jump, class, repeat
and group number) and raises when it is not one. That holds the matcher inside the pattern, but it does not know which
pattern was meant; that is what the key and the checksum are for.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import json
import lzma
import re
import sys
from array import array
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_FORMAT = b"solace crisis lexicon, compiled form 1"
#: The number type of one code: ``SRE_CODE`` is ``Py_UCS4`` (``_sre.CODESIZE`` is 4), in the byte order of the machine.
_CODE_TYPE = "I"
_SIZE_BYTES = 8


class CompiledFormError(ValueError):
    """The file is not one to use. ``str()`` is one word: ``different`` or ``damaged``."""


def _sre() -> Any:
    return importlib.import_module("_sre")


def machine() -> tuple[str, ...]:
    """What the code of a pattern depends on besides its text and the Python files of ``re``: this very interpreter."""
    sre = _sre()
    return (sys.version, str(sys.implementation.cache_tag), sys.byteorder, *(
        f"{name}={getattr(sre, name)}" for name in ("MAGIC", "CODESIZE", "MAXREPEAT", "MAXGROUPS")))


def key_of(parts: Iterable[bytes]) -> str:
    """The key of a file that is made from ``parts`` by this interpreter."""
    digest = hashlib.sha256()
    for part in (_FORMAT, *(text.encode() for text in machine()), *parts):
        digest.update(b"%d:" % len(part) + part)
    return digest.hexdigest()


def code_of(text: str, flags: int) -> list[int]:
    """The code that ``re.compile(text, flags)`` makes its pattern from."""
    compiler = importlib.import_module("re._compiler")
    code: list[int] = compiler._code(importlib.import_module("re._parser").parse(text, flags), flags)
    return code


def pattern_from(text: str, flags: int, code: list[int], groups: int, names: dict[str, int]) -> re.Pattern[str]:
    """The pattern of ``code``, made the way ``re._compiler.compile`` ends. Raises when ``code`` is not one."""
    by_index: list[str | None] = [None] * (groups + 1)
    for name, index in names.items():
        by_index[index] = name
    found: re.Pattern[str] = _sre().compile(text, flags, code, groups, names, tuple(by_index))
    return found


def _to_json(value: Any) -> Any:
    """YAML reads the date of a sign-off as a date, which JSON has no form for."""
    if type(value) is datetime.date:
        return {"date": value.isoformat()}
    raise TypeError(f"no form for a {type(value).__name__}")


def _from_json(value: dict[str, Any]) -> Any:
    return datetime.date.fromisoformat(value["date"]) if value.keys() == {"date"} else value


def _checksum(key: bytes, body: bytes) -> bytes:
    return hashlib.sha256(key + b"\n" + body).hexdigest().encode()


def pack(key: str, facts: Mapping[str, Any], codes: Iterable[Iterable[int]]) -> bytes:
    """The bytes of a file: ``facts`` (what JSON can hold, and dates) and the codes of all patterns, one after another."""
    numbers = array(_CODE_TYPE)
    for code in codes:
        numbers.extend(code)
    whole = numbers.tobytes()
    text = json.dumps(facts, separators=(",", ":"), default=_to_json).encode()
    body = lzma.compress(len(whole).to_bytes(_SIZE_BYTES, "big") + whole + text, preset=1)
    return b"\n".join((_FORMAT, key.encode(), _checksum(key.encode(), body), body))


def unpack(data: bytes, key: str) -> tuple[dict[str, Any], Sequence[int]]:
    """(facts, the codes of all patterns) of a file that was made under ``key``. Raises ``CompiledFormError``."""
    parts = data.split(b"\n", 3)
    if len(parts) != 4 or parts[0] != _FORMAT:
        raise CompiledFormError("damaged")
    _, made_from, checksum, body = parts
    if checksum != _checksum(made_from, body):
        raise CompiledFormError("damaged")
    if made_from != key.encode():
        raise CompiledFormError("different")
    whole = memoryview(lzma.decompress(body))
    end = _SIZE_BYTES + int.from_bytes(whole[:_SIZE_BYTES], "big")
    facts: dict[str, Any] = json.loads(bytes(whole[end:]), object_hook=_from_json)
    return facts, whole[_SIZE_BYTES:end].cast(_CODE_TYPE)


__all__ = ["CompiledFormError", "code_of", "key_of", "machine", "pack", "pattern_from", "unpack"]
