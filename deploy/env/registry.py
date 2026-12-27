"""The IF-02 deployment env registry (``deploy/env/env-contract.yaml``) and synthetic values.

Each registry row describes one container variable for one set of services:

- ``name``: the variable the container sees; ``services``: the compose services that get it;
- ``source``: the env-file / secrets-store key it is interpolated from (None: a compose literal). For a
  secret it is also the name of its file under ``/run/secrets``: the container gets ``file_variable(row)``
  (``NAME_FILE``) and never the value (IF-22). A secret that each service has its own value of is ``NAME.<service>``:
  only that service mounts the file, as ``/run/secrets/NAME`` (``mount_path``). An env file cannot hold such a name;
- ``derive``: for a secret that is built from others, and that nobody supplies. Either a template, for example
  ``redis://:{REDIS_PASSWORD}@redis:6379/0``, or one of ``KEY_DERIVATIONS``: the public half of the RS256 signing keys,
  which is public but always has to fit the private one, so it arrives as a file next to it;
- ``profiles``: ``dev`` (docker-compose.yml) and/or ``strict`` (+ docker-compose.prod.yml);
- ``secret``, ``format`` (one of ``FORMATS``), ``required_in_strict`` (the strict overlay uses
  ``${SOURCE:?...}``), ``dev_default`` (the committed dev fallback or literal, None when the value
  is empty unless supplied), ``strict_default`` (the strict value when the source is unset),
  ``example`` (placeholder for operator-supplied non-secrets), ``group`` (``.env.example``
  heading; ``legacy`` for aliases awaiting retirement), ``notes`` and ``retired``.

The same ``name`` may appear in several rows with different services or sources.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import string
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import yaml

REGISTRY_PATH = Path(__file__).with_name("env-contract.yaml")

APP_SERVICES: tuple[str, ...] = (
    "orchestrator-service",
    "user-service",
    "safety-service",
    "notification-service",
    "diagnosis-service",
    "memory-service",
    "therapy-service",
    "personality-service",
    "analytics-service",
)

# The services that call the LLM (D-04): exactly these get the LLM_* and BEDROCK_* settings.
LLM_SERVICES: tuple[str, ...] = (
    "orchestrator-service",
    "safety-service",
    "therapy-service",
    "diagnosis-service",
    "personality-service",
)

# D-04: AWS credentials come from the host's instance role, never from env or secrets. No registry row may
# name one of these and no container may receive one. The bearer token is a static Bedrock API key that
# botocore prefers over the role.
DENIED_NAMES: frozenset[str] = frozenset({
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_BEARER_TOKEN_BEDROCK",
})

# The uid that reads /run/secrets in each container; a container that is not named here reads as root. Compose mounts
# the host's file as it is and ignores uid, gid and mode, so a 0400 file must belong to its reader (WS-03.8).
SECRET_READER_UIDS: dict[str, int] = {**dict.fromkeys((*APP_SERVICES, "migrate"), 1000), "grafana": 472, "alertmanager": 65534}

# Containers that read as root and keep CAP_DAC_OVERRIDE, so they can share the 0400 file of another uid.
ROOT_READERS_WITH_DAC_OVERRIDE: frozenset[str] = frozenset({"postgres", "redis", "pg-backup", "pg-restore", "backup", "weaviate"})

PROFILES: tuple[str, ...] = ("dev", "strict")

FORMATS: frozenset[str] = frozenset({
    "text", "int", "bool", "url", "email", "hostport", "csv", "json",
    "urlsafe24", "urlsafe48", "hex64", "fernet", "bcrypt", "pem",
})

# Formats generate_value can produce without an example.
GENERATED_FORMATS: frozenset[str] = frozenset({"urlsafe24", "urlsafe48", "hex64", "fernet", "bcrypt", "pem"})

# Required in strict, but blank in generated dev files: the client logs in when it has a username, and the dev mail
# sink offers no login, so a generated value would stop every mail and crisis page.
DEV_BLANK_SECRETS: frozenset[str] = frozenset({"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD"})

# Extra sources (names the compose files still interpolate but the registry no longer lists)
# get this format when synthetic_values is asked for them.
EXTRA_SOURCE_FORMAT = "urlsafe48"

# The RS256 signing keys (IF-04, D-03): one of user-service for user tokens, one of each service for service tokens.
USER_KEY = "AUTH_PRIVATE_KEY_PEM"
RETIRED_USER_KEYS = "AUTH_RETIRED_PUBLIC_KEYS_JSON"   # {key id: public PEM}, optional: user keys that still verify
SERVICE_KEYS: dict[str, str] = {service: f"SERVICE_TOKEN_PRIVATE_KEY_PEM.{service}" for service in APP_SERVICES}
MIN_RSA_BITS = 2048

# What ``derive`` may say instead of a template, and the private keys that each one needs.
KEY_DERIVATIONS: dict[str, tuple[str, ...]] = {
    "rsa-user-keyset": (USER_KEY,),                       # {key id: public PEM}, with the retired user keys
    "rsa-user-kid": (USER_KEY,),                          # the key id of the user key
    "rsa-service-keyset": tuple(SERVICE_KEYS.values()),   # {service: public PEM}
}

_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SERVICE_SOURCE = re.compile(r"^([A-Z][A-Z0-9_]*)\.([a-z][a-z0-9-]*)$")
_BCRYPT_ALPHABET = "./" + string.ascii_uppercase + string.ascii_lowercase + string.digits


class RegistryError(ValueError):
    """The registry file is malformed or internally inconsistent."""


class SecretOwnershipError(ValueError):
    """No single uid can own the file of these secrets (``names``)."""

    def __init__(self, names: Iterable[str]) -> None:
        self.names = list(names)
        super().__init__(f"no single owner can serve every reader of {', '.join(self.names)}")


@dataclass(frozen=True)
class EnvVar:
    name: str
    services: tuple[str, ...]
    source: str | None = None
    derive: str | None = None
    profiles: tuple[str, ...] = PROFILES
    secret: bool = False
    format: str = "text"
    required_in_strict: bool = False
    dev_default: str | None = None
    strict_default: str | None = None
    example: str | None = None
    group: str = ""
    notes: str = ""
    retired: bool = False


_FIELD_NAMES = frozenset(f.name for f in fields(EnvVar))
_TEXT_FIELDS = ("dev_default", "strict_default", "example", "derive")


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    raise TypeError(f"expected a scalar, got {type(value).__name__}")


def _as_tuple(value: Any, what: str, where: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise RegistryError(f"{where}: {what} must be a list")
    if not all(isinstance(v, str) and v for v in value):
        raise RegistryError(f"{where}: {what} must hold non-empty strings")
    return tuple(value)


def template_sources(source: str, template: str) -> list[str]:
    """The sources that the ``derive`` value of ``source`` needs; at least one."""
    if template in KEY_DERIVATIONS:
        return list(KEY_DERIVATIONS[template])
    try:
        names = [name for _, name, _, _ in string.Formatter().parse(template) if name is not None]
    except ValueError as exc:
        raise RegistryError(f"{source}: derive is not a template ({exc})") from None
    if not names:
        raise RegistryError(f"{source}: derive names no source")
    return names


def _row(raw: Any, index: int) -> EnvVar:
    where = f"variables[{index}]"
    if not isinstance(raw, dict):
        raise RegistryError(f"{where}: each row must be a mapping")
    unknown = set(raw) - _FIELD_NAMES
    if unknown:
        raise RegistryError(f"{where}: unknown keys {sorted(unknown)}")
    name = raw.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise RegistryError(f"{where}: name must be an upper-case env name")
    where = f"{where} ({name})"
    source = raw.get("source")
    own = _SERVICE_SOURCE.fullmatch(source) if isinstance(source, str) else None
    if source is not None and not own and (not isinstance(source, str) or not _NAME.match(source)):
        raise RegistryError(f"{where}: source must be an upper-case env name, NAME.<service> or null")
    kwargs: dict[str, Any] = {"name": name, "source": source,
                              "services": _as_tuple(raw.get("services"), "services", where)}
    if "profiles" in raw:
        kwargs["profiles"] = _as_tuple(raw["profiles"], "profiles", where)
        if not set(kwargs["profiles"]) <= set(PROFILES):
            raise RegistryError(f"{where}: profiles must be a subset of {list(PROFILES)}")
    for flag in ("secret", "required_in_strict", "retired"):
        if flag in raw:
            if not isinstance(raw[flag], bool):
                raise RegistryError(f"{where}: {flag} must be true or false")
            kwargs[flag] = raw[flag]
    for key in _TEXT_FIELDS:
        try:
            kwargs[key] = _as_text(raw.get(key))
        except TypeError as exc:
            raise RegistryError(f"{where}: {key}: {exc}") from None
    for key in ("format", "group", "notes"):
        if key in raw:
            if not isinstance(raw[key], str):
                raise RegistryError(f"{where}: {key} must be a string")
            kwargs[key] = raw[key]
    row = EnvVar(**kwargs)
    if row.format not in FORMATS:
        raise RegistryError(f"{where}: format {row.format!r} is not one of {sorted(FORMATS)}")
    if not row.group:
        raise RegistryError(f"{where}: group is required")
    if row.secret and (row.strict_default is not None or row.example is not None):
        raise RegistryError(f"{where}: a secret has no committed strict_default or example")
    if own and not (row.secret and own[1] == name and row.services == (own[2],)):
        raise RegistryError(f"{where}: {source} must be the secret {own[1]} of {own[2]} alone")
    if row.derive is not None and not (row.secret and row.source):
        raise RegistryError(f"{where}: derive is for a secret with a source")
    if row.required_in_strict and row.source is None:
        raise RegistryError(f"{where}: a compose literal cannot be required_in_strict")
    return row


def _check_consistency(rows: list[EnvVar]) -> None:
    seen: set[tuple[str, str]] = set()
    by_source: dict[str, EnvVar] = {}
    for row in rows:
        for service in row.services:
            if (row.name, service) in seen:
                raise RegistryError(f"{row.name} is registered twice for {service}")
            seen.add((row.name, service))
        if row.source is None or row.retired:
            continue
        first = by_source.setdefault(row.source, row)
        if (first.secret, first.format, first.derive) != (row.secret, row.format, row.derive):
            raise RegistryError(f"rows sourced from {row.source} disagree on secret/format/derive "
                                f"({first.name} vs {row.name})")
    for source, first in by_source.items():
        for needed in template_sources(source, first.derive) if first.derive is not None else ():
            password = by_source.get(needed)
            if password is None or not password.secret or password.derive is not None:
                raise RegistryError(f"{source} is derived from {needed}, which is not a secret source an operator supplies")
    for source, rows_for_source in sources(rows, "strict").items():
        required = any(r.required_in_strict for r in rows_for_source)
        if required and source != "ENVIRONMENT" and not rows_for_source[0].secret:
            if not any(r.example for r in rows_for_source):
                raise RegistryError(f"{source} is required in strict but no row gives an example")


def load_registry(path: Path = REGISTRY_PATH) -> list[EnvVar]:
    """Parse and validate the registry file; rows keep file order."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("variables"), list):
        raise RegistryError(f"{path}: expected a mapping with a 'variables' list")
    rows = [_row(raw, i) for i, raw in enumerate(data["variables"])]
    _check_consistency(rows)
    return rows


def sources(registry: Iterable[EnvVar], profile: str | None = None) -> dict[str, list[EnvVar]]:
    """Non-retired rows grouped by source (file order), for one profile or for any profile."""
    out: dict[str, list[EnvVar]] = {}
    for row in registry:
        if row.source and not row.retired and (profile is None or profile in row.profiles):
            out.setdefault(row.source, []).append(row)
    return out


def file_variable(row: EnvVar) -> str:
    """The container variable that names a secret's file: ``NAME_FILE``, or Grafana's own ``NAME__FILE``."""
    return f"{row.name}__FILE" if row.name.startswith("GF_") else f"{row.name}_FILE"


def is_service_source(source: str) -> bool:
    """Whether ``source`` is ``NAME.<service>``, the file of one service, which no env file can name."""
    return _SERVICE_SOURCE.fullmatch(source) is not None


def mount_path(row: EnvVar) -> str:
    """Where a container finds the file of a secret: ``/run/secrets/<source>``, without the service of ``NAME.<service>``."""
    return "/run/secrets/" + (row.source or row.name).partition(".")[0]


def _secret_heads(registry: Iterable[EnvVar], profile: str | None) -> dict[str, list[EnvVar]]:
    return {s: rows for s, rows in sources(registry, profile).items() if rows[0].secret}


def file_secret_sources(registry: Iterable[EnvVar], profile: str | None = None) -> list[str]:
    """The secret sources somebody supplies or generates, one file each (file order; derived ones left out)."""
    return [source for source, rows in _secret_heads(registry, profile).items() if rows[0].derive is None]


def file_content(fmt: str, value: str) -> str:
    """``value`` as its secret file holds it. A ``pem`` may come on one line with ``\\n`` escapes (an env file or a SOPS
    file); its file has real line breaks, so every reader sees one form."""
    return value.replace("\\n", "\n") if fmt == "pem" else value


# The key functions work with the cryptography package alone, because the tools image that renders on a strict host
# (deploy/sops/Dockerfile) has no jwt and no structlog for solace_security.keys. No message may quote a key.


def _public_pem(public_key: Any) -> str:
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    return public_key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode("ascii")


def _key_id(public_key: Any) -> str:
    """The ``kid`` of a user key: the first 16 hex characters of the SHA-256 of its DER SubjectPublicKeyInfo. It is never
    chosen by hand, so it always fits the key and a new key always has a new one."""
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    return hashlib.sha256(public_key.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)).hexdigest()[:16]


def _public_half(source: str, private_pem: str) -> Any:
    """The public key of the private key that ``source`` holds; anything but a usable RSA key is refused."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    try:
        key = load_pem_private_key(file_content("pem", private_pem).encode("utf-8"), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise RegistryError(f"{source} holds no private key in PEM form without a passphrase") from None
    if not isinstance(key, rsa.RSAPrivateKey) or key.key_size < MIN_RSA_BITS:
        raise RegistryError(f"{source} must hold an RSA key of at least {MIN_RSA_BITS} bits")
    return key.public_key()


def _retired_user_keys(text: str) -> dict[str, str]:
    """The keyset of ``RETIRED_USER_KEYS``. Every service trusts it and user-service publishes it, so each entry must be
    a public RSA key under its own key id."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    if not text.strip():
        return {}
    keyset: dict[str, str] = {}
    try:
        entries = json.loads(text)
        if not isinstance(entries, dict):
            raise ValueError
        for kid, pem in entries.items():
            key = load_pem_public_key(file_content("pem", pem).encode("utf-8"))
            if not isinstance(key, rsa.RSAPublicKey) or key.key_size < MIN_RSA_BITS or kid != _key_id(key):
                raise ValueError
            keyset[kid] = _public_pem(key)
    except (ValueError, TypeError, AttributeError, UnsupportedAlgorithm):
        raise RegistryError(f"{RETIRED_USER_KEYS} must be a JSON object of public RSA keys, each under its own key id") from None
    return keyset


def _derive_from_keys(kind: str, values: Mapping[str, str]) -> str:
    if kind == "rsa-user-kid":
        return _key_id(_public_half(USER_KEY, values[USER_KEY]))
    retired = _retired_user_keys(values.get(RETIRED_USER_KEYS) or "")
    if kind == "rsa-user-keyset":
        user = _public_half(USER_KEY, values[USER_KEY])
        return json.dumps({_key_id(user): _public_pem(user)} | retired)
    keyset = {service: _public_pem(_public_half(source, values[source])) for service, source in SERVICE_KEYS.items()}
    # whoever holds a key can sign everything that is checked with it, so no key may have two names
    named = [(SERVICE_KEYS[service], pem) for service, pem in keyset.items()]
    named += [(RETIRED_USER_KEYS, pem) for pem in retired.values()]
    if values.get(USER_KEY):
        named.append((USER_KEY, _public_pem(_public_half(USER_KEY, values[USER_KEY]))))
    holder: dict[str, str] = {}
    for source, pem in named:
        first = holder.setdefault(pem, source)
        if first != source and {first, source} != {USER_KEY, RETIRED_USER_KEYS}:
            raise RegistryError(f"{first} and {source} hold the same key; every signer needs its own")
    return json.dumps(keyset)


def derive_value(source: str, template: str, values: Mapping[str, str]) -> str:
    """The value of the ``derive`` source ``source``, built from ``values``; a missing or empty ingredient is refused."""
    names = template_sources(source, template)
    missing = [name for name in names if not values.get(name)]
    if missing:
        raise RegistryError(f"{source} is derived from {', '.join(missing)}, which has no value")
    if template in KEY_DERIVATIONS:
        return _derive_from_keys(template, values)
    return template.format(**{name: values[name] for name in names})


def derive_secrets(registry: Iterable[EnvVar], values: Mapping[str, str], profile: str | None = None) -> dict[str, str]:
    """``derive_value`` of every ``derive`` source of ``profile``."""
    return {source: derive_value(source, rows[0].derive, values)
            for source, rows in _secret_heads(registry, profile).items() if rows[0].derive is not None}


def secret_file_owner(registry: Iterable[EnvVar], source: str) -> int:
    """The uid that owns the 0400 file of ``source``: the one non-root uid that reads it, else root.

    ``SecretOwnershipError`` when nobody reads it, when two non-root uids do, or when a root container outside
    ``ROOT_READERS_WITH_DAC_OVERRIDE`` would have to read the file of another uid.
    """
    readers = {s for row in registry if row.source == source and row.secret and not row.retired for s in row.services}
    uids = {SECRET_READER_UIDS.get(service, 0) for service in readers}
    others = uids - {0}
    plain_root = {s for s in readers if SECRET_READER_UIDS.get(s, 0) == 0} - ROOT_READERS_WITH_DAC_OVERRIDE
    if not uids or len(others) > 1 or (others and plain_root):
        raise SecretOwnershipError([source])
    return others.pop() if others else 0


def secret_values_for_render(
    registry: Iterable[EnvVar], profile: Literal["dev", "strict"], *, values: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The content of every secret file ``profile`` mounts: ``values`` first, then a fresh value for a source that
    strict requires (dev: except ``DEV_BLANK_SECRETS``), "" for an optional one, and the derived ones.

    An optional file must exist, or compose cannot mount it; empty means the feature behind it stays off.
    """
    rows = list(registry)
    given = values or {}
    blank = DEV_BLANK_SECRETS if profile == "dev" else frozenset()
    out: dict[str, str] = {}
    for source in file_secret_sources(rows, profile):
        users = sources(rows, profile)[source]
        if source in given:
            out[source] = file_content(users[0].format, given[source])
        elif source not in blank and any(r.required_in_strict for r in users):
            out[source] = file_content(users[0].format, generate_value(users[0].format))
        else:
            out[source] = ""
    return out | derive_secrets(rows, out, profile)


def _pem_private_key() -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode("ascii")
    # Single-lined with literal \n escapes, as a SOPS or env file holds it (``file_content`` restores them).
    return pem.strip().replace("\n", "\\n")


def generate_value(fmt: str, *, example: str | None = None) -> str:
    """A fresh random value for a secret format, or ``example`` for any other format.

    ``bcrypt`` yields a ``$2a$14$``-prefixed 60-character string with the bcrypt alphabet. It is
    shaped like a hash but is not one; it exists for render tests only.
    """
    if fmt == "urlsafe24":
        return secrets.token_urlsafe(24)
    if fmt == "urlsafe48":
        return secrets.token_urlsafe(48)
    if fmt == "hex64":
        return secrets.token_hex(32)
    if fmt == "fernet":
        from cryptography.fernet import Fernet

        return Fernet.generate_key().decode("ascii")
    if fmt == "bcrypt":
        return "$2a$14$" + "".join(secrets.choice(_BCRYPT_ALPHABET) for _ in range(53))
    if fmt == "pem":
        return _pem_private_key()
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}")
    if example is None:
        raise ValueError(f"format {fmt!r} has no generator; the registry row needs an example")
    return example


def synthetic_values(
    registry: Iterable[EnvVar],
    *,
    profile: Literal["dev", "strict"],
    environment: str,
    extra_sources: Iterable[str] = (),
) -> dict[str, str]:
    """Interpolation values for rendering or booting ``profile`` with ``ENVIRONMENT=environment``.

    dev: only ``ENVIRONMENT``, so every committed dev default applies (as on a fresh checkout).
    strict: ``ENVIRONMENT``, a fresh value for every source a row requires in strict (secrets
    generated or derived, non-secrets from their ``example``) and every non-secret source with an
    ``example`` (operator-supplied settings). Optional secrets stay unset. A strict container reads the
    secrets from files, so they belong in ``SOLACE_SECRETS_DIR``, not in the env file.
    ``extra_sources`` get fresh ``urlsafe48`` values in both profiles.
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    registry = list(registry)
    values: dict[str, str] = {"ENVIRONMENT": environment}
    if profile == "strict":
        for source, rows in sources(registry, profile).items():
            if source in values:
                continue
            head = rows[0]
            example = next((r.example for r in rows if r.example is not None), None)
            required = any(r.required_in_strict for r in rows)
            if head.secret:
                if required and head.derive is None:
                    values[source] = generate_value(head.format)
            elif example is not None:
                values[source] = example
            elif required:
                raise RegistryError(f"{source} is required in strict but has no example")
        values.update(derive_secrets(registry, values, profile))
    for name in extra_sources:
        values.setdefault(name, generate_value(EXTRA_SOURCE_FORMAT))
    return values


def write_synthetic_env(
    path: Path,
    *,
    profile: Literal["dev", "strict"],
    environment: str,
    registry: Iterable[EnvVar] | None = None,
) -> None:
    """Write ``synthetic_values`` as a compose ``--env-file`` (single-quoted lines, mode 0600), without the secrets,
    which strict reads from files only.

    The values are written, never printed.
    """
    from deploy.env.compose_render import format_env_file

    rows = list(registry) if registry is not None else load_registry()
    secret = {r.source for r in rows if r.secret}
    values = synthetic_values(rows, profile=profile, environment=environment)
    text = format_env_file({k: v for k, v in values.items() if k not in secret})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
