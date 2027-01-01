"""The escrow bundle: the key material of an environment, encrypted to one custodian (MVP-350, D-07, D-09, WS-03.10).

    python -m deploy.key_escrow keygen --identity PRIVATE.pem --public PUBLIC.pem
    python -m deploy.key_escrow export --env E --sops-file F --recipient PUBLIC.pem --out BUNDLE   # needs SOPS_AGE_KEY_FILE
    python -m deploy.key_escrow verify --bundle BUNDLE --identity PRIVATE.pem --key-ids FILE
    python -m deploy.key_escrow recover --bundle BUNDLE --identity PRIVATE.pem --out FILE          # plaintext, on a tmpfs

The SOPS file of an environment is encrypted to the custodians too (deploy/secrets/escrow-recipients.txt), so it is the first
way back. The bundle is the second one: it needs neither the repository nor age, and holds the names of
``deploy.key_ids.KEY_MATERIAL``, without which the stored data cannot be read. ``verify`` compares it with the ``key-ids.json``
of the host or with the ``manifest.json`` of a backup, so it notices a bundle from before a rotation.

Encryption: an ephemeral X25519 key, HKDF-SHA256 (info ``solace-escrow-v1``) and AES-256-GCM, with the other fields of the
bundle as associated data. No existing file is ever replaced, and only names are printed, never a value.
Exit codes: 0 done; 1 refused or failed; 2 bad arguments. Runbook: docs/runbooks/secrets.md, "Escrow".
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from deploy.env.registry import load_registry, sources
from deploy.key_ids import KEY_MATERIAL, fingerprint
from deploy.render_secrets import (
    STRICT_ENVIRONMENTS,
    SecretMissingError,
    SecretSource,
    SopsFileSource,
    _belongs_to,
    _filesystem_type,
)

VERSION = 1
INFO = b"solace-escrow-v1"
# Deleted unused (WS-12.13): nothing was stored under them and no export holds them, but the manifest of an older backup still
# names them. deploy/backup/solace-restore.sh leaves out the same three.
DELETED_KEYS = frozenset({"FERNET_TOKEN_KEY", "FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY"})
_HEADER = ("version", "environment", "created_at", "recipient_fingerprint", "ephemeral_public", "nonce")


def generate_escrow_keypair() -> tuple[bytes, bytes]:
    """A new escrow identity: its private and its public key, both PEM. The private one goes offline, to its custodian."""
    key = X25519PrivateKey.generate()
    return (key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
            key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))


def _raw(key: X25519PublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _recipient_fingerprint(key: X25519PublicKey) -> str:
    return hashlib.sha256(_raw(key)).hexdigest()[:16]


def _load(pem: bytes, *, private: bool) -> Any:
    kind = X25519PrivateKey if private else X25519PublicKey
    try:
        key = serialization.load_pem_private_key(pem, password=None) if private else serialization.load_pem_public_key(pem)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        key = None
    if not isinstance(key, kind):   # raised outside the except block: the error of the library stays out of it
        raise ValueError(f"not {'an escrow identity (a private' if private else 'an escrow recipient (a public'} X25519 key in PEM form)")
    return key


def _cipher(shared: bytes, ephemeral: X25519PublicKey, recipient: X25519PublicKey) -> AESGCM:
    return AESGCM(HKDF(algorithm=hashes.SHA256(), length=32, salt=_raw(ephemeral) + _raw(recipient), info=INFO).derive(shared))


def _associated(bundle: Mapping[str, Any]) -> bytes:
    return json.dumps([bundle[name] for name in _HEADER]).encode("utf-8")


def _write_new(path: Path, data: bytes) -> None:
    """Write a file that does not exist yet, 0400; a failure leaves none behind."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o400)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


def export_bundle(source: SecretSource, environment: str, recipient_public_pem: bytes, out: Path) -> list[str]:
    """Encrypt the key material of ``source`` to one custodian and write it to the new file ``out``; returns the names.

    An optional key that is not used is left out. ``SecretMissingError`` when a required one has no value.
    """
    if environment not in STRICT_ENVIRONMENTS:
        raise ValueError(f"the environment must be one of {', '.join(STRICT_ENVIRONMENTS)}")
    recipient = _load(recipient_public_pem, private=False)
    given = {name: source.get(name) for name in KEY_MATERIAL}
    material = {name: value for name, value in given.items() if value is not None and value.strip()}
    rows = sources(load_registry(), "strict")
    missing = [n for n in KEY_MATERIAL if n not in material and any(row.required_in_strict for row in rows[n])]
    if missing:
        raise SecretMissingError(missing)
    ephemeral, nonce = X25519PrivateKey.generate(), secrets.token_bytes(12)
    bundle: dict[str, Any] = {
        "version": VERSION, "environment": environment, "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recipient_fingerprint": _recipient_fingerprint(recipient),
        "ephemeral_public": base64.b64encode(_raw(ephemeral.public_key())).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
    }
    cipher = _cipher(ephemeral.exchange(recipient), ephemeral.public_key(), recipient)
    sealed = cipher.encrypt(nonce, json.dumps(material).encode("utf-8"), _associated(bundle))
    bundle["ciphertext"] = base64.b64encode(sealed).decode("ascii")
    _write_new(Path(out), (json.dumps(bundle, indent=2) + "\n").encode("ascii"))
    return list(material)


def recover_bundle(bundle: Path, identity_private_pem: bytes) -> dict[str, str]:
    """The key material of a bundle. ``ValueError`` for another identity and for a file that is damaged or changed."""
    identity = _load(identity_private_pem, private=True)
    try:
        doc = json.loads(Path(bundle).read_text(encoding="utf-8"))
        version, recipient = doc["version"], doc["recipient_fingerprint"]
        ephemeral = X25519PublicKey.from_public_bytes(base64.b64decode(doc["ephemeral_public"], validate=True))
        nonce, sealed = (base64.b64decode(doc[name], validate=True) for name in ("nonce", "ciphertext"))
        associated = _associated(doc)
    except (ValueError, TypeError, KeyError):
        raise ValueError("the file is not an escrow bundle") from None
    if version != VERSION:
        raise ValueError("the escrow bundle has another version than this program")
    if recipient != _recipient_fingerprint(identity.public_key()):
        raise ValueError("the escrow bundle is for another identity")
    try:
        plain = _cipher(identity.exchange(ephemeral), ephemeral, identity.public_key()).decrypt(nonce, sealed, associated)
        return dict(json.loads(plain))
    except (InvalidTag, ValueError):
        raise ValueError("the escrow bundle was changed or is damaged") from None


def verify_bundle(bundle: Path, identity_private_pem: bytes, key_ids: Mapping[str, Any]) -> list[str]:
    """Open the bundle in memory and compare it with the key ids of a host or of a backup; returns the names that fit.

    ``ValueError`` names every key that is missing in the bundle or is another one, and refuses key ids that name no key.
    ``DELETED_KEYS`` are not compared.
    """
    wanted = {name: key_id for name, key_id in key_ids.items() if isinstance(key_id, str) and key_id and name not in DELETED_KEYS}
    if not wanted:
        raise ValueError("there is no key id to compare the bundle with")
    material = recover_bundle(bundle, identity_private_pem)
    wrong = [name for name, key_id in wanted.items() if name not in material or fingerprint(name, material[name]) != key_id]
    if wrong:
        raise ValueError(f"the escrow bundle does not hold the present key of {', '.join(sorted(wrong))}; export a new one")
    return list(wanted)


def _build_source(path: Path) -> SecretSource:
    return SopsFileSource(path)


def _identity(path: Path) -> bytes:
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise ValueError("the permissions of the identity file let other users in; use mode 0400")
    return path.read_bytes()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m deploy.key_escrow", description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    options = {
        "--env": {"choices": STRICT_ENVIRONMENTS}, "--sops-file": {"help": "deploy/secrets/<env>.sops.yaml"},
        "--identity": {"help": "the private key of a custodian (PEM)"}, "--public": {"help": "the new public key (PEM)"},
        "--recipient": {"help": "the public key of a custodian (PEM)"}, "--bundle": {}, "--out": {"help": "a file that does not exist yet"},
        "--key-ids": {"help": "key-ids.json of the host, or manifest.json of a backup"},
    }
    for name, text, needs in (("keygen", "make an escrow identity", ("--identity", "--public")),
                              ("export", "write a bundle", ("--env", "--sops-file", "--recipient", "--out")),
                              ("verify", "does a bundle hold the present keys?", ("--bundle", "--identity", "--key-ids")),
                              ("recover", "write the keys of a bundle in clear", ("--bundle", "--identity", "--out"))):
        command = commands.add_parser(name, help=text)
        for option in needs:
            command.add_argument(option, required=True, **({} if option == "--env" else {"type": Path, "metavar": "FILE"}), **options[option])
    return parser


def _run(args: argparse.Namespace) -> str:
    if args.command == "keygen":
        private_pem, public_pem = generate_escrow_keypair()
        _write_new(args.identity, private_pem)
        _write_new(args.public, public_pem)
        return f"wrote the private key {args.identity} and the public key {args.public}"
    if args.command == "export":
        if not _belongs_to(args.sops_file, args.env):
            raise ValueError(f"{args.sops_file} is not the file of {args.env}: expected {args.env}.sops.yaml")
        names = export_bundle(_build_source(args.sops_file), args.env, args.recipient.read_bytes(), args.out)
        return f"wrote {args.out} with {len(names)} keys: {', '.join(names)}"
    identity = _identity(args.identity)
    if args.command == "verify":
        try:
            ids = json.loads(args.key_ids.read_text(encoding="utf-8"))
        except ValueError:
            ids = None
        ids = ids.get("key_ids", ids) if isinstance(ids, dict) else None
        if not isinstance(ids, dict):
            raise ValueError(f"{args.key_ids} holds no key ids")
        names = verify_bundle(args.bundle, identity, ids)
        deleted = sorted(name for name in DELETED_KEYS if ids.get(name))
        note = f". {args.key_ids} names keys that this release no longer has: {', '.join(deleted)}. No stored data needs them"
        return f"{args.bundle} holds the present keys: {', '.join(names)}{note if deleted else ''}"
    if sys.platform.startswith("linux") and _filesystem_type(args.out.absolute().parent) != "tmpfs":
        raise ValueError(f"{args.out} is not on a tmpfs; key material in clear must never reach a disk")
    material = recover_bundle(args.bundle, identity)
    _write_new(args.out, json.dumps(material).encode("utf-8"))
    return f"wrote {len(material)} keys IN CLEAR to {args.out}: {', '.join(material)}. Encrypt them again and delete that file"


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse: --help (0) or a usage error (2), already reported
        return exc.code if isinstance(exc.code, int) else 2
    try:
        print(f"key_escrow: {_run(args)}")
    except (OSError, RuntimeError, ValueError) as exc:
        # an OSError names its file; no other library error gets here with its own text
        print(f"key_escrow: {f'{exc.strerror}: {exc.filename}' if isinstance(exc, OSError) else exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
