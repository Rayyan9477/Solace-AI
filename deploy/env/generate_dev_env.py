"""Development secrets generated per developer, one file each (MVP-349, WS-03.7). Optional and for dev only.

    python -m deploy.env.generate_dev_env [--out DIR] [--rotate] [--no-tls] [--mode 0644]
    COMPOSE_FILE=docker-compose.yml:docker-compose.secrets.yml     # add to .env in an editor; Windows separates with ;
    docker compose up -d

A plain ``docker compose up`` needs neither: it uses the public dev-only defaults of docker-compose.yml. With the
overlay every container reads the files written here instead, as strict containers read theirs. ``DIR`` is
``./.secrets/dev`` (git and every image build ignore ``.secrets``); another one goes into ``SOLACE_SECRETS_DIR``.

It writes one file per secret source of deploy/env/env-contract.yaml that dev mounts:

* a fresh value in the registry's format for every source strict requires, the RS256 signing keys among them (one for
  user tokens, one of each service), and what is derived from those: the URLs with a password and the public keysets.
  User tokens stay HS256 until ``AUTH_ALGORITHM=RS256`` is in .env, and HS256 ones are accepted until
  ``AUTH_ACCEPT_LEGACY_HS256=false`` is there too, as in strict;
* an empty file for the optional ones and for the SMTP login (``DEV_BLANK_SECRETS``): a generated value would switch
  a feature on with a false credential. A developer who needs such a key writes it into its file, never into .env,
  and recreates the containers (``docker compose up -d --force-recreate``);
* ``BASIC_AUTH_HASH`` as a real bcrypt hash, with its password in ``BASIC_AUTH_PASSWORD`` (mounted nowhere);
* ``key-ids.json``, which names the key material by ids for the manifests of the backups (deploy/key_ids.py);
* unless ``--no-tls``, the three Postgres TLS files of ``scripts.db.gen_certs`` (dev does not mount them; a local
  strict stack does).

An existing file stops the run before anything is written, unless ``--rotate`` is given. Rotation replaces every
generated value and keeps what a developer wrote into an optional file. The Postgres roles keep the passwords of
the volume's first start and stored data keeps its old key, so a rotation needs ``docker compose down -v``.

Access: ``DIR`` is 0700. The files are ``--mode`` (0640) with the group ``SOLACE_SECRETS_GID`` (1000), which every
container that mounts one joins; a developer who may not use that group gets the group to set printed instead.
On Windows the directory is restricted to the current user. Only names are printed, never a value.

Exit codes: 0 written; 1 refused or failed; 2 bad arguments.
"""
from __future__ import annotations

import argparse
import contextlib
import getpass
import os
import secrets
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from deploy.env.registry import EnvVar, load_registry, secret_values_for_render, sources
from deploy.key_ids import KEY_IDS_FILE, key_ids, key_ids_text
from scripts.db import gen_certs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path(".secrets") / "dev"
DEFAULT_MODE = 0o640
DEFAULT_GID = 1000
GID_VARIABLE = "SOLACE_SECRETS_GID"
HASH_SOURCE = "BASIC_AUTH_HASH"
PASSWORD_FILE = "BASIC_AUTH_PASSWORD"  # noqa: S105 - a file name
BCRYPT_ROUNDS = 10  # Caddy checks it on every dashboard request; a dev password needs no more


def _basic_auth() -> dict[str, str]:
    import bcrypt

    password = secrets.token_urlsafe(24)
    hashed = bcrypt.hashpw(password.encode("ascii"), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("ascii")
    return {HASH_SOURCE: hashed, PASSWORD_FILE: password}


def _group() -> int:
    return int(os.environ.get(GID_VARIABLE) or DEFAULT_GID)


def _give_to_group(path: Path, gid: int) -> bool:
    """Give ``path`` to group ``gid``; False when the current user may not (not root and not a member)."""
    if os.name == "nt":
        return True
    try:
        os.chown(path, -1, gid)
    except PermissionError:
        return False
    return True


def _restrict(directory: Path) -> None:
    """Only the current user may enter ``directory``; a container reaches a mounted file without it."""
    if os.name != "nt":
        os.chmod(directory, 0o700)
        return
    with contextlib.suppress(OSError, subprocess.SubprocessError):  # best effort: Docker Desktop shares by user
        subprocess.run(["icacls", str(directory), "/inheritance:r", "/grant:r",  # noqa: S603, S607
                        f"{getpass.getuser()}:(OI)(CI)F"], capture_output=True, timeout=60, check=False)


def _write(path: Path, value: str, mode: int, gid: int | None) -> None:
    """Write ``path`` through a private temporary file, so no reader ever sees a partial or an open one."""
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(value.encode("utf-8"))
        if gid is not None:
            _give_to_group(temporary, gid)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_tls(out_dir: Path) -> None:
    # --force: generate() has already checked these names against --rotate
    if gen_certs.main(["--out", str(out_dir), "--force"]) != 0:
        raise RuntimeError("scripts.db.gen_certs failed")


def _kept(out_dir: Path, name: str) -> str:
    """What a developer wrote into an optional file, or ""."""
    path = out_dir / name
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def generate(out_dir: Path, *, registry: Iterable[EnvVar] | None = None, rotate: bool = False, with_tls: bool = True,
             mode: int = DEFAULT_MODE) -> list[str]:
    """Write every dev secret into ``out_dir`` and return the file names.

    Raises ``FileExistsError`` (naming the files) when a target exists and ``rotate`` is False; nothing is
    written then.
    """
    rows = list(registry) if registry is not None else load_registry()
    out_dir = Path(out_dir)
    values = secret_values_for_render(rows, "dev")
    if HASH_SOURCE in sources(rows, "dev"):
        values |= _basic_auth()
    targets = [*values, KEY_IDS_FILE, *(gen_certs.FILES if with_tls else ())]
    present = [name for name in targets if (out_dir / name).exists()]
    if present and not rotate:
        raise FileExistsError(f"{out_dir} already holds {', '.join(present)}")
    # a value made here is never empty, so an empty one marks a file that belongs to the developer
    values = {name: value or _kept(out_dir, name) for name, value in values.items()}
    values[KEY_IDS_FILE] = key_ids_text(key_ids(values))

    out_dir.mkdir(parents=True, exist_ok=True)
    _restrict(out_dir)
    gid = _group()
    for name, value in values.items():
        private = name == PASSWORD_FILE
        _write(out_dir / name, value, 0o600 if private else mode, None if private else gid)
    if with_tls:
        _write_tls(out_dir)
    return targets


def _mode(text: str) -> int:
    try:
        mode = int(text, 8)
    except ValueError:
        raise argparse.ArgumentTypeError("must be octal, for example 0640") from None
    if not 0o400 <= mode <= 0o777 or mode & 0o133:
        raise argparse.ArgumentTypeError("must let the owner read, and nobody else write or anyone execute")
    return mode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deploy.env.generate_dev_env", description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / DEFAULT_OUT, metavar="DIR",
                        help="the directory to write (default: .secrets/dev of this checkout)")
    parser.add_argument("--rotate", action="store_true", help="replace the generated values of an earlier run")
    parser.add_argument("--no-tls", action="store_true", help="skip the Postgres TLS files")
    parser.add_argument("--mode", type=_mode, default=DEFAULT_MODE, metavar="OCTAL", help="file mode (default: 0640)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    try:
        names = generate(args.out, rotate=args.rotate, with_tls=not args.no_tls, mode=args.mode)
    except (OSError, RuntimeError, ValueError) as exc:
        hint = "; pass --rotate to replace the generated values" if isinstance(exc, FileExistsError) else ""
        print(f"generate_dev_env: {exc}{hint}", file=sys.stderr)
        return 1
    print(f"generate_dev_env: wrote {len(names)} files to {args.out}: {', '.join(names)}")
    if args.rotate:
        print("generate_dev_env: an existing Postgres volume keeps the old passwords; run: docker compose down -v")
    if args.out.resolve() != (Path.cwd() / DEFAULT_OUT).resolve():
        print(f"generate_dev_env: set SOLACE_SECRETS_DIR={args.out.resolve().as_posix()}")
    probe = args.out / HASH_SOURCE
    if os.name != "nt" and not args.mode & 0o004 and not _give_to_group(probe, _group()):
        print(f"generate_dev_env: you cannot give files to group {_group()}; set {GID_VARIABLE}={probe.stat().st_gid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
