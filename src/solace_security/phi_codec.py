"""Solace-AI PHI field codec (IF-13): AES-256-GCM text columns bound to their field and owner.

Usage::

    codec = get_phi_codec()
    stored = codec.encrypt(note, field="therapy_sessions.summary", owner_id=user_id)
    note = codec.decrypt(stored, field="therapy_sessions.summary", owner_id=user_id)

A stored value is ``enc:v1:<key_id>:<base64url(nonce || ciphertext || tag), no padding>``. ``field`` is
always ``table.column``: field and owner are authenticated, so a value copied to another column or
another user's row does not decrypt.

Rotation is by key id (MVP-351): set a new ``ENCRYPTION_MASTER_KEY`` with a new ``ENCRYPTION_KEY_ID``
and move the old pair into ``ENCRYPTION_RETIRED_KEYS_JSON`` (``{key_id: master_key}``). Retired keys only
decrypt; a pair may be removed only when no stored row carries its id. One master key under two ids is
refused, so an id cannot be renamed without a new key. ``ENCRYPTION_SEARCH_HASH_SALT`` does not rotate:
a new salt breaks every stored search hash and crisis pseudonym.

``crisis_pseudonym(user_id)`` replaces the user id in the crisis records kept after an erasure (D-24).
It needs the search salt only, so it works in a service that holds no master key.

No exception raised here carries a plaintext, key, salt or ciphertext value, in its text or in its
exception chain. A ``PHIDecryptError`` means the row could not be read; callers must let it surface
and never turn it into an empty result.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any
from uuid import UUID

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_security.encryption import (
    KEY_SIZE,
    NONCE_SIZE,
    TAG_SIZE,
    EncryptionSettings,
    parse_master_key,
)
from solace_security.production_guards import is_strict_environment

MIN_SEARCH_SALT_SIZE = 16

_RETIRED_KEYS_VAR = "ENCRYPTION_RETIRED_KEYS_JSON"
_PREFIX = "enc:v1:"
_KEY_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,32}")
_ENVELOPE_PATTERN = re.compile(r"enc:v1:([A-Za-z0-9_-]{1,32}):([A-Za-z0-9_-]+)")
_PURPOSE_SEPARATOR = "\x1f"
_CRISIS_PSEUDONYM_PURPOSE = "crisis_pseudonym"


class PHIConfigError(Exception):
    """The codec cannot be built. Not a ``ValueError``: the runtime maps those to 400 BAD_REQUEST."""


class PHIDecryptError(Exception):
    """A stored value cannot be read. Not a ``ValueError``: this is a 500, never the client's fault."""


def _derive_data_key(master: bytes, key_id: str) -> bytes:
    """Derive the AES-256 data key of ``key_id`` from its master key."""
    return HKDF(
        algorithm=hashes.SHA256(), length=KEY_SIZE, salt=None, info=b"solace-phi:" + key_id.encode()
    ).derive(master)


def _refuse_duplicate_ids(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook``: plain ``json.loads`` keeps the last duplicate and loses the other key."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise PHIConfigError(f"{_RETIRED_KEYS_VAR} holds the same key id twice")
    return result


def _parse_retired_keys(
    text: str, *, active_key_id: str, active_master: bytes, strict: bool
) -> dict[str, bytes]:
    """Decode ``ENCRYPTION_RETIRED_KEYS_JSON``; blank means no retired key.

    A key repeated under another id is refused: the new key was pasted over the old one, whose rows
    are then unreadable, or only the id was changed and the master key was never rotated.

    No message quotes an id or a value, and nothing is raised inside an ``except`` block:
    ``JSONDecodeError`` keeps the whole document in ``.doc``.
    """
    if not text.strip():
        return {}
    try:
        entries = json.loads(text, object_pairs_hook=_refuse_duplicate_ids)
        valid_json = True
    except (ValueError, RecursionError):
        valid_json = False
    if not valid_json:
        raise PHIConfigError(f"{_RETIRED_KEYS_VAR} is not valid JSON")
    if not isinstance(entries, dict):
        raise PHIConfigError(f"{_RETIRED_KEYS_VAR} must be a JSON object of key id to master key")
    keys: dict[str, bytes] = {}
    for key_id, value in entries.items():
        if not _KEY_ID_PATTERN.fullmatch(key_id):
            raise PHIConfigError(
                f"{_RETIRED_KEYS_VAR} holds an invalid key id: it must match ^[A-Za-z0-9_-]{{1,32}}$"
            )
        if key_id == active_key_id:
            raise PHIConfigError(
                f"{_RETIRED_KEYS_VAR} holds the active key id: a new master key needs a new ENCRYPTION_KEY_ID"
            )
        master = None
        if isinstance(value, str):
            try:
                master = parse_master_key(value, strict=strict)
            except ValueError:
                pass  # its text names ENCRYPTION_MASTER_KEY, the wrong variable to repair
        if master is None:
            raise PHIConfigError(
                f"{_RETIRED_KEYS_VAR} holds an invalid master key: use 64 hex characters or 'base64:' "
                "followed by base64 of 32 bytes (a raw 32-character value only in development and test)"
            )
        if master == active_master:
            raise PHIConfigError(
                f"{_RETIRED_KEYS_VAR} holds the active master key: a retired id needs its own old key"
            )
        if master in keys.values():
            raise PHIConfigError(
                f"{_RETIRED_KEYS_VAR} holds the same master key twice: each retired id needs its own old key"
            )
        keys[key_id] = master
    return keys


def _utf8(text: str, what: str) -> bytes:
    """Encode ``text``; the UnicodeEncodeError, which holds the whole text, does not escape."""
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        pass
    raise ValueError(f"{what} is not valid Unicode text")


def _associated_data(field: str, owner_id: str | UUID) -> bytes:
    """``<field>:<owner>``, the owner in canonical UUID form when it is a UUID."""
    if not isinstance(field, str):
        raise TypeError(f"field must be str, not {type(field).__name__}")
    if not field.strip() or ":" in field:
        raise ValueError("field must be a non-blank name without ':'")
    if not isinstance(owner_id, str | UUID):
        raise TypeError(f"owner_id must be str or UUID, not {type(owner_id).__name__}")
    owner = str(owner_id)
    if not owner.strip():
        raise ValueError("owner_id must not be blank")
    try:
        owner = str(UUID(owner))
    except ValueError:
        pass  # a non-UUID owner is bound exactly as given
    return _utf8(f"{field}:{owner}", "field or owner_id")


def _require_search_salt(salt: bytes) -> None:
    """The strict rule for the search salt; surrounding whitespace does not count towards its length."""
    if len(salt.strip()) < MIN_SEARCH_SALT_SIZE:
        raise PHIConfigError(
            f"ENCRYPTION_SEARCH_HASH_SALT must be at least {MIN_SEARCH_SALT_SIZE} bytes in staging and production"
        )


def _purpose_hash(salt: bytes, value: str, purpose: str) -> str:
    """HMAC-SHA256 of ``purpose`` and ``value``: the one formula of search hashes and pseudonyms."""
    message = _utf8(purpose + _PURPOSE_SEPARATOR + value, "search_hash value")
    return hmac.new(salt, message, hashlib.sha256).hexdigest()


def _require_text(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str or None, not {type(value).__name__}")


class PHICodec:
    """Encrypts, decrypts and search-hashes PHI text. Build it with ``get_phi_codec()``.

    ``keys`` maps each key id to a 32-byte master key; one data key per id is derived here, once
    (MVP-187). New values use ``active_key_id``; every id in ``keys`` can decrypt.
    """

    def __init__(
        self,
        *,
        active_key_id: str,
        keys: Mapping[str, bytes],
        search_salt: bytes,
        allow_plaintext: bool,
    ) -> None:
        # The messages never quote a key id: an operator who swaps id and key puts the key there.
        ciphers: dict[str, AESGCM] = {}
        for key_id, master in keys.items():
            if not isinstance(key_id, str) or not _KEY_ID_PATTERN.fullmatch(key_id):
                raise PHIConfigError("a PHI key id does not match ^[A-Za-z0-9_-]{1,32}$")
            if not isinstance(master, bytes) or len(master) != KEY_SIZE:
                raise PHIConfigError(f"every PHI master key must be exactly {KEY_SIZE} bytes")
            ciphers[key_id] = AESGCM(_derive_data_key(master, key_id))
        if active_key_id not in ciphers:
            raise PHIConfigError("the active PHI key id has no key")
        if not allow_plaintext:
            _require_search_salt(search_salt)
        self._active_key_id = active_key_id
        self._ciphers = ciphers
        self._search_salt = search_salt
        self._allow_plaintext = allow_plaintext

    @classmethod
    def from_settings(cls, settings: EncryptionSettings, *, strict: bool | None = None) -> PHICodec:
        """Build the codec from settings; strict when asked for OR when ``ENVIRONMENT`` is strict."""
        strict = bool(strict) or is_strict_environment()
        # Parsed again: settings.master_key_bytes knows only the bare ENVIRONMENT, not a service's own.
        try:
            master = parse_master_key(settings.master_key.get_secret_value(), strict=strict)
            search_salt = _utf8(
                settings.search_hash_salt.get_secret_value(), "ENCRYPTION_SEARCH_HASH_SALT"
            )
        except ValueError as exc:
            failure = str(exc)  # both raise a fixed text that never holds the value
        else:
            # Parsed here and not in the settings, which the legacy encryptor builds too.
            retired = _parse_retired_keys(
                settings.retired_keys_json.get_secret_value(),
                active_key_id=settings.key_id,
                active_master=master,
                strict=strict,
            )
            return cls(
                active_key_id=settings.key_id,
                keys={settings.key_id: master} | retired,
                search_salt=search_salt,
                allow_plaintext=not strict,
            )
        raise PHIConfigError(failure)

    @property
    def active_key_id(self) -> str:
        """The id of the key that encrypts new values."""
        return self._active_key_id

    def encrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        """Encrypt ``value`` for one ``table.column`` of one owner. ``None`` stays ``None``."""
        if value is None:
            return None
        _require_text(value, f"value of field {field}")
        associated_data = _associated_data(field, owner_id)
        plaintext = _utf8(value, f"value of field {field}")
        nonce = os.urandom(NONCE_SIZE)
        sealed = nonce + self._ciphers[self._active_key_id].encrypt(
            nonce, plaintext, associated_data
        )
        return f"{_PREFIX}{self._active_key_id}:{base64.urlsafe_b64encode(sealed).decode().rstrip('=')}"

    def decrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        """Decrypt a stored value; raises ``PHIDecryptError`` when it cannot be read.

        A value without the envelope prefix is returned as it is outside staging and production,
        and refused there.
        """
        if value is None:
            return None
        _require_text(value, f"value of field {field}")
        associated_data = _associated_data(field, owner_id)
        if not value.startswith(_PREFIX):
            if self._allow_plaintext:
                return value
            raise PHIDecryptError(f"unencrypted value refused for field {field}")
        # The whole envelope is checked before the key id is named: clear text that happens to
        # start with the prefix must not reach a log through "unknown key id".
        key_id, sealed = self._open_envelope(value, field)
        cipher = self._ciphers.get(key_id)
        if cipher is None:
            raise PHIDecryptError(f"unknown key id {key_id}")
        try:
            plaintext = cipher.decrypt(sealed[:NONCE_SIZE], sealed[NONCE_SIZE:], associated_data)
        except InvalidTag:
            raise PHIDecryptError(f"ciphertext authentication failed for field {field}") from None
        try:
            return plaintext.decode("utf-8")
        except UnicodeDecodeError:  # it holds the whole plaintext, so it is not chained
            pass
        raise PHIDecryptError(f"malformed ciphertext for field {field}")

    @staticmethod
    def _open_envelope(value: str, field: str) -> tuple[str, bytes]:
        """Split an envelope into its key id and its ``nonce || ciphertext || tag`` bytes."""
        match = _ENVELOPE_PATTERN.fullmatch(value)
        if match is not None:
            key_id, payload = match.groups()
            try:
                sealed = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
            except ValueError:
                sealed = b""  # an impossible length; the pattern refused foreign characters
            if len(sealed) >= NONCE_SIZE + TAG_SIZE:
                return key_id, sealed
        raise PHIDecryptError(f"malformed ciphertext for field {field}")

    def search_hash(self, value: str, *, purpose: str) -> str:
        """Deterministic hash for equality lookups, scoped to ``purpose`` (normally ``table.column``)."""
        if not isinstance(value, str) or not isinstance(purpose, str):
            raise TypeError("search_hash value and purpose must be str")
        if not purpose.strip() or _PURPOSE_SEPARATOR in purpose:
            raise ValueError("search_hash purpose must be a non-blank name")
        return _purpose_hash(self._search_salt, value, purpose)

    def encrypt_fields(
        self, row: Mapping[str, Any], fields: Iterable[str], *, owner_id: str | UUID
    ) -> dict[str, Any]:
        """Return a copy of ``row`` with ``fields`` encrypted; a missing column raises ``KeyError``.

        The bound field name is the column key alone, so the result is read back with
        ``decrypt_fields`` and not with ``decrypt(field="table.column")``.
        """
        result = dict(row)
        for name in fields:
            result[name] = self.encrypt(result[name], field=name, owner_id=owner_id)
        return result

    def decrypt_fields(
        self, row: Mapping[str, Any], fields: Iterable[str], *, owner_id: str | UUID
    ) -> dict[str, Any]:
        """Return a copy of ``row`` with ``fields`` decrypted; the inverse of ``encrypt_fields``."""
        result = dict(row)
        for name in fields:
            result[name] = self.decrypt(result[name], field=name, owner_id=owner_id)
        return result


class _SearchSaltSettings(BaseSettings):
    """The search salt alone: ``EncryptionSettings`` cannot be built without a master key."""

    search_hash_salt: SecretStr = SecretStr("")
    model_config = SettingsConfigDict(
        env_prefix="ENCRYPTION_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )


_codec: PHICodec | None = None
_search_salt: bytes | None = None  # of crisis_pseudonym; the codec keeps its own
_codec_strict = False  # sticky: once a caller asked for strict, no later caller gets a lax codec
_codec_lock = threading.Lock()


def _apply_strictness(strict: bool | None) -> None:
    """Turn the process strict when asked for; the codec and salt read before that are dropped.

    The caller holds ``_codec_lock``.
    """
    global _codec, _search_salt, _codec_strict
    if not _codec_strict and (strict or is_strict_environment()):
        _codec_strict = True
        _codec = None
        _search_salt = None


def get_phi_codec(*, strict: bool | None = None) -> PHICodec:
    """Return the process-wide codec, built from ``ENCRYPTION_*`` on first use.

    It is strict when any caller passed ``strict=True`` (a service's own environment) or the bare
    ``ENVIRONMENT`` is strict; a lax codec is then replaced, and never the other way round.
    Raises ``PHIConfigError`` on any settings or key error; a failure is not cached.
    """
    global _codec
    with _codec_lock:
        _apply_strictness(strict)
        if _codec is None:
            _codec = PHICodec.from_settings(_load_settings(), strict=_codec_strict)
        return _codec


def reset_phi_codec() -> None:
    """Forget the process-wide codec, search salt and strictness (tests only)."""
    global _codec, _search_salt, _codec_strict
    with _codec_lock:
        _codec = None
        _search_salt = None
        _codec_strict = False


def _load_settings() -> EncryptionSettings:
    """Read ``EncryptionSettings``; raised outside the ``except`` block so no input is chained."""
    try:
        return EncryptionSettings()
    except Exception as exc:
        # Only the plain ValueError of EncryptionSettings.__init__ is known to hold no value.
        failure = str(exc) if type(exc) is ValueError else type(exc).__name__
    raise PHIConfigError(f"invalid ENCRYPTION_* settings: {failure}")


def _load_search_salt() -> bytes:
    """Read the search salt; raised outside the ``except`` block so no input is chained."""
    try:
        return _SearchSaltSettings().search_hash_salt.get_secret_value().encode("utf-8")
    except Exception as exc:
        failure = type(exc).__name__  # the text of a UnicodeEncodeError can hold the salt
    raise PHIConfigError(f"ENCRYPTION_SEARCH_HASH_SALT cannot be read: {failure}")


def crisis_pseudonym(user_id: UUID | str, *, strict: bool | None = None) -> UUID:
    """Return the stable pseudonym of ``user_id`` for crisis records kept after an erasure (D-24).

    For a ``UUID`` it equals ``UUID(hex=codec.search_hash(str(user_id), purpose="crisis_pseudonym")[:32])``
    but reads ``ENCRYPTION_SEARCH_HASH_SALT`` only; every text form of one UUID gives one pseudonym.
    Strictness is that of ``get_phi_codec``; strict raises ``PHIConfigError`` for a missing or short
    salt, and a failure is not cached. An id that is not a UUID raises ``ValueError`` without the value.
    """
    global _search_salt
    try:
        canonical = str(UUID(str(user_id)))
    except ValueError:
        canonical = None  # UUID quotes a 32-character value in its error, so it is not chained
    if canonical is None:
        raise ValueError("user_id must be a UUID")
    with _codec_lock:
        _apply_strictness(strict)
        if _search_salt is None:
            salt = _load_search_salt()
            if _codec_strict:
                _require_search_salt(salt)
            _search_salt = salt
        salt = _search_salt
    return UUID(hex=_purpose_hash(salt, canonical, _CRISIS_PSEUDONYM_PURPOSE)[:32])


def encrypt_fields(
    row: Mapping[str, Any], fields: Iterable[str], *, owner_id: str | UUID
) -> dict[str, Any]:
    """``PHICodec.encrypt_fields`` on the process-wide codec."""
    return get_phi_codec().encrypt_fields(row, fields, owner_id=owner_id)


def decrypt_fields(
    row: Mapping[str, Any], fields: Iterable[str], *, owner_id: str | UUID
) -> dict[str, Any]:
    """``PHICodec.decrypt_fields`` on the process-wide codec."""
    return get_phi_codec().decrypt_fields(row, fields, owner_id=owner_id)
