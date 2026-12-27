#!/usr/bin/env python
"""Generate the RS256 keys that sign user tokens and service tokens (C.3, MVP-209), as files for local use.

Usage:
    python scripts/generate_jwt_keys.py --out-dir DIR [--services all|NAME,...] [--rotate]

Writes one file per value into DIR, named as the variable that it is for (IF-22). A private key is never printed:
the output is the list of file names.
  - AUTH_PRIVATE_KEY_PEM                     user-service only, keep secret
  - AUTH_ACTIVE_KID                          user-service; the id of that key, derived from it
  - AUTH_PUBLIC_KEYS_JSON                    all services
  - SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>  that service only, as SERVICE_TOKEN_PRIVATE_KEY_PEM; keep secret
  - SERVICE_TOKEN_PUBLIC_KEYS_JSON           all services

DIR belongs to its owner alone, and so does every file. Existing files are replaced only with --rotate: the previous
user key then still verifies, the one before it does not, and a service key that is not named stays. After a
compromise use a new directory instead. Every service has to start again with the new files.

Staging and production do not use this script: docs/runbooks/secrets.md makes their keys inside the SOPS file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_public_key

from solace_security.keys import generate_rsa_keypair
from solace_security.service_auth import ServiceIdentity

SERVICES = tuple(service.value for service in ServiceIdentity)
USER_FILES = ("AUTH_PRIVATE_KEY_PEM", "AUTH_ACTIVE_KID", "AUTH_PUBLIC_KEYS_JSON")
SERVICE_PRIVATE = "SERVICE_TOKEN_PRIVATE_KEY_PEM"
SERVICE_PUBLIC = "SERVICE_TOKEN_PUBLIC_KEYS_JSON"


def _services(value: str) -> tuple[str, ...]:
    names = SERVICES if value == "all" else tuple(name.strip() for name in value.split(","))
    unknown = [name for name in names if name not in SERVICES]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown service {', '.join(map(repr, unknown))}; known: {', '.join(SERVICES)}")
    return names


def _key_id(public_pem: str) -> str:
    """The id that deploy/env/registry.py gives the same key."""
    der = load_pem_public_key(public_pem.encode()).public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(der).hexdigest()[:16]


def _keyset(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(path: Path, content: str) -> None:
    """Replace ``path`` in one step by a file that only its owner can read, from its first byte on."""
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8", newline="\n") as file:
        file.write(content)
    os.replace(part, path)


def generate(out_dir: Path, services: tuple[str, ...]) -> dict[str, str]:
    """The files to write: ``{name: content}``."""
    private_pem, public_pem, _ = generate_rsa_keypair("user")
    kid = _key_id(public_pem)
    keyset = {kid: public_pem}
    previous = out_dir / "AUTH_ACTIVE_KID"
    if previous.exists():
        old_kid = previous.read_text(encoding="utf-8").strip()
        keyset |= {k: pem for k, pem in _keyset(out_dir / "AUTH_PUBLIC_KEYS_JSON").items() if k == old_kid}
    files = dict(zip(USER_FILES, (private_pem.strip(), kid, json.dumps(keyset)), strict=True))
    if services:
        service_keyset = _keyset(out_dir / SERVICE_PUBLIC)
        for name in services:
            private_pem, service_keyset[name], _ = generate_rsa_keypair(name)
            files[f"{SERVICE_PRIVATE}.{name}"] = private_pem.strip()
        files[SERVICE_PUBLIC] = json.dumps(service_keyset)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the RS256 keys of user tokens and service tokens as files.")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the files; made if it does not exist")
    parser.add_argument("--services", type=_services, default=(), metavar="all|NAME,...",
                        help="also write a key for these services")
    parser.add_argument("--rotate", action="store_true", help="replace existing files")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    names = [*USER_FILES]
    if args.services:
        names += [SERVICE_PUBLIC, *(f"{SERVICE_PRIVATE}.{name}" for name in args.services)]
    existing = [name for name in names if (out_dir / name).exists()]
    if existing and not args.rotate:
        parser.error(f"{', '.join(existing)}: already in the directory; pass --rotate to replace")
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and out_dir.stat().st_mode & 0o077:
        parser.error("other users can open the directory; make it private first (chmod 700)")

    files = generate(out_dir, args.services)
    for name, content in files.items():
        _write(out_dir / name, content)
    print("\n".join(files))


if __name__ == "__main__":
    main()
