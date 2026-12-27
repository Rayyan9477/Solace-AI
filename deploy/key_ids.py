"""Which keys a backup needs, without a key: ``key-ids.json``, next to the secret files (MVP-350, WS-03.10).

Both writers of a secrets directory (deploy/render_secrets.py, deploy/env/generate_dev_env.py) write it with the secrets, in
one step. The backup agent copies it into the ``manifest.json`` of each base backup, and a restore compares the two: rows
under a key that the host no longer has would come back unreadable (deploy/backup/solace-restore.sh).

One flat JSON object, one entry per line, because the scripts read it with sed:

- ``"<NAME>": "<id>"`` for each name of ``KEY_MATERIAL``; "" for an optional key that is not used;
- ``"retired"``: a list of ``ENCRYPTION_MASTER_KEY/<key id>/<id>`` and ``AUDIT_HMAC_KEY/<id>``, the keys of the two files of
  retired keys. ``<id>`` is the one that the key had while it was in use.

An id is an HMAC that is keyed by the secret itself, so it says nothing about the key; still, it stays in root's files and in
the encrypted backups' directory, and nothing logs it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Iterable, Mapping
from pathlib import Path

from deploy.env.registry import SERVICE_KEYS, USER_KEY, EnvVar, file_secret_sources, load_registry

KEY_IDS_FILE = "key-ids.json"
RETIRED = "retired"
MASTER_KEY, RETIRED_MASTER_KEYS = "ENCRYPTION_MASTER_KEY", "ENCRYPTION_RETIRED_KEYS_JSON"
AUDIT_KEY, RETIRED_AUDIT_KEYS = "AUDIT_HMAC_KEY", "AUDIT_HMAC_RETIRED_KEYS_JSON"

_PREFIX = b"solace-key-id-v1:"
_PHI_KEY_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")   # ENCRYPTION_KEY_ID, as solace_security.phi_codec accepts it
_MIN_KEY_CHARACTERS = 32

# Losing one of these loses data (or, for the signing keys, every session at once). The registry decides which exist.
_KEY_NAMES = frozenset({
    MASTER_KEY, "ENCRYPTION_SEARCH_HASH_SALT", RETIRED_MASTER_KEYS, AUDIT_KEY, RETIRED_AUDIT_KEYS, "FERNET_TOKEN_KEY",
    "FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY", "BACKUP_ENCRYPTION_KEY", USER_KEY, *SERVICE_KEYS.values(),
})


def key_material(registry: Iterable[EnvVar]) -> tuple[str, ...]:
    """The secrets of a strict environment that nobody can replace by a new value without a loss."""
    return tuple(name for name in file_secret_sources(registry, "strict") if name in _KEY_NAMES)


KEY_MATERIAL: tuple[str, ...] = key_material(load_registry())


def fingerprint(name: str, value: str) -> str:
    """The id of the key ``value`` under ``name``. A PEM has one id, on one line (SOPS) as with line breaks (its file)."""
    key = value.replace("\\n", "\n").removesuffix("\n")
    return hmac.new(key.encode("utf-8"), _PREFIX + name.encode("ascii"), hashlib.sha256).hexdigest()[:16]


def _parsed(name: str, text: str) -> object:
    try:
        return json.loads(text) if text.strip() else None
    except (ValueError, RecursionError):
        raise ValueError(f"{name} is not valid JSON") from None


def _is_key(value: object) -> bool:
    return isinstance(value, str) and len(value) >= _MIN_KEY_CHARACTERS


def _retired_ids(values: Mapping[str, str]) -> list[str]:
    masters = _parsed(RETIRED_MASTER_KEYS, values.get(RETIRED_MASTER_KEYS) or "") or {}
    # the length: with id and key swapped, a key would be written here in clear
    if not isinstance(masters, dict) or not all(_PHI_KEY_ID.fullmatch(i) and _is_key(key) for i, key in masters.items()):
        raise ValueError(f"{RETIRED_MASTER_KEYS} must be a JSON object of key id to master key")
    audits = _parsed(RETIRED_AUDIT_KEYS, values.get(RETIRED_AUDIT_KEYS) or "") or []
    if not isinstance(audits, list) or not all(map(_is_key, audits)):
        raise ValueError(f"{RETIRED_AUDIT_KEYS} must be a JSON array of keys")
    return sorted([f"{MASTER_KEY}/{key_id}/{fingerprint(MASTER_KEY, key)}" for key_id, key in masters.items()]
                  + [f"{AUDIT_KEY}/{fingerprint(AUDIT_KEY, key)}" for key in audits])


def key_ids(values: Mapping[str, str], names: Iterable[str] = KEY_MATERIAL) -> dict[str, str | list[str]]:
    """The content of ``key-ids.json`` for the secrets ``values``. ``ValueError`` (names only) when a file of retired keys
    cannot be read: the services would not start on it either."""
    ids: dict[str, str | list[str]] = {n: fingerprint(n, values[n]) if values.get(n) else "" for n in sorted(names)}
    return ids | {RETIRED: list(_retired_ids(values))}


def key_ids_text(ids: Mapping[str, str | list[str]]) -> str:
    return json.dumps(ids, indent=2) + "\n"


def write_key_ids(secrets_dir: Path, names: Iterable[str] = KEY_MATERIAL) -> Path:
    """Write ``key-ids.json`` for the secret files that are in ``secrets_dir`` (each of ``names`` must exist)."""
    names = list(names)
    text = key_ids_text(key_ids({n: (secrets_dir / n).read_text(encoding="utf-8") for n in names}, names))
    path = secrets_dir / KEY_IDS_FILE
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.chmod(temporary, 0o644)   # as readable as the synthetic secrets beside it; the strict render uses its own 0400
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
