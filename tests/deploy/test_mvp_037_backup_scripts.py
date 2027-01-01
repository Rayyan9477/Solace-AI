"""MVP-037: the backup and restore scripts themselves, run on the host with the real gpg and stand-ins for Postgres,
su-exec and the AWS CLI. What they refuse, what a metric stamp means, and what survives a crash, a key rotation,
another cluster and a failing upload. The real containers: test_mvp_037_backup_restore.py."""
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from deploy.key_ids import KEY_IDS_FILE, KEY_MATERIAL, key_ids, key_ids_text
from scripts.db import gen_certs
from tests.deploy.conftest import REPO

pytestmark = pytest.mark.skipif(os.name == "nt" or not shutil.which("gpg"), reason="runs the container's POSIX scripts with gpg")

KEY, PASSWORD = "synthetic-backup-key-0001-" + "k" * 24, "synthetic-superuser-pw"
SYSID, OTHER = 7300000000000000001, 7300000000000000002
MATERIAL = {n: f"synthetic-{n}-" + "m" * 32 for n in KEY_MATERIAL} | {"BACKUP_ENCRYPTION_KEY": KEY} | dict.fromkeys(
    ("ENCRYPTION_RETIRED_KEYS_JSON", "AUDIT_HMAC_RETIRED_KEYS_JSON"), "")
SCRIPTS = {"solace-backup": "solace-backup.sh", "solace-restore": "solace-restore.sh", "solace-backup-cli": "solace-backup-cli.sh"}
HOUR = 3600

STUBS = {
    "su-exec": 'shift; exec "$@"',
    "chown": "exit 0",
    # server = "<system id>|<timeline>|<archiver ok: t or f>"; no file: Postgres does not answer
    "psql": ('echo "$* PGSSLMODE=$PGSSLMODE" >> "$STATE/psql.log"\n'
             'case "$*" in *ssl_cert_file*) [ ! -e "$STATE/no-file-right" ] || exit 3; cat "$STATE/server.crt" 2>/dev/null; exit 0 ;; *pg_read_file*) cat "$STATE/history"; exit ;; *pg_is_in_recovery*) echo "f|2026-12-25T03:00:00Z"; exit ;; esac\n'
             '[ -e "$STATE/server" ] || { echo "psql: error: synthetic reason" >&2; exit 2; }\n'
             # pg_switch_wal: Postgres ends the open segment and archives it, as its archive_command does
             'case "$*" in *pg_switch_wal*) cat "$STATE/open-name"; [ ! -e "$STATE/open" ] || [ -e "$STATE/archiver-hangs" ] ||\n'
             '  [ ! -e "$STATE/../wal-spool/.enabled" ] || mv "$STATE/open" "$STATE/../wal-spool/$(cat "$STATE/open-name")"; exit ;; esac\n'
             'cat "$STATE/server"'),
    "pg_isready": 'exit "$(cat "$STATE/isready" 2>/dev/null || echo 2)"',
    "pg_basebackup": ('echo "$* PGSSLMODE=$PGSSLMODE" >> "$STATE/base.log"\n'
                      'while [ "$1" != -D ]; do shift; done; mkdir -p "$2"; cp "$STATE"/image/* "$2"/; cat "$STATE/end" >&2\n'
                      '[ ! -e "$STATE/base-fails" ]'),
    "pg_ctl": 'echo "$*" >> "$STATE/pg_ctl.log"; case "$*" in *start*) [ ! -e "$STATE/start-fails" ] && rm -f "$DATA/recovery.signal" ;; esac',
    # commits = "<segment> <date> <time>" for each transaction that ended in it
    "pg_waldump": ('while [ "${1#-}" != "$1" ]; do shift 2; done\nfor name; do grep "^$name " "$STATE/commits" 2>/dev/null | while read -r _ day time; do\n'
                   'echo "rmgr: Transaction len (rec/tot): 34/34, tx: 735, lsn: 0/1, prev 0/1, desc: COMMIT $day $time UTC; inval msgs"; done; done'),
    "pg_controldata": 'cat "$1/global/pg_control"',
    "aws": 'echo "$*" >> "$STATE/aws.log"; [ ! -e "$STATE/aws-fails" ]',
}


def _tar(path, files):
    with tarfile.open(path, "w:gz") as archive:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            archive.addfile(info, io.BytesIO(text))


def segment(n, timeline=1):
    return f"{timeline:08X}{0:08X}{n:08X}"


class Host:
    """The container's directories below ``root``, the scripts with their paths moved there, and the stand-ins."""

    def __init__(self, root: Path):
        self.root, self.state = root, root / "state"
        self.target, self.spool, self.work = root / "backup-target", root / "wal-spool", root / "work"
        self.textfile, self.data, self.replay = root / "textfile", root / "data", root / "wal-restore"
        self.secrets, self.bin = root / "secrets", root / "bin"
        for d in (self.state / "image", self.target, self.spool, self.work, self.textfile, self.data, self.replay, self.secrets,
                  self.bin, root / "tmpfs", root / "solace"):
            d.mkdir(parents=True)
        paths = {"/run/secrets": self.secrets, "/backup-target": self.target, "/wal-spool": self.spool, "/work": self.work,
                 "/textfile": self.textfile, "/run/solace-backup": root / "tmpfs", "/run/solace": root / "solace", "/var/lib/postgresql/data": self.data,
                 "/wal-restore": self.replay}
        for name, file in SCRIPTS.items():
            text = (REPO / "deploy/backup" / file).read_text(encoding="utf-8")
            pattern = re.compile(r"(?<![\w./-])(" + "|".join(map(re.escape, sorted(paths, key=len, reverse=True))) + r")(?![\w-])")
            self._script(name, pattern.sub(lambda m: str(paths[m[1]]), text))
        for name, body in STUBS.items():
            self._script(name, "#!/bin/sh\n" + body + "\n")
        self.key(KEY)
        self.ids = root / "solace" / KEY_IDS_FILE
        self.material()
        (self.secrets / "POSTGRES_SUPERUSER_PASSWORD").write_text(PASSWORD + "\n")
        (self.secrets / "postgres-ca.crt").write_bytes(_own_certificate(datetime(2040, 1, 1, tzinfo=UTC)))
        self.server()
        self.open_wal(1)
        self.base_image(2)
        (self.state / "history").write_text("1\t0/5000000\tno recovery target specified\n")
        self.env = {"PATH": f"{self.bin}:{os.environ['PATH']}", "STATE": str(self.state), "DATA": str(self.data), "HOME": str(root),
                    "ENVIRONMENT": "test", "BACKUP_BASE_INTERVAL_SECONDS": "86400", "BACKUP_WAL_PUSH_SECONDS": "1",
                    "BACKUP_RETENTION_DAYS": "35", "BACKUP_S3_URI": "", "BACKUP_KMS_KEY_ID": "", "ENCRYPTION_KEY_ID": "k1"}
        self.agents = []

    def _script(self, name, text):
        (self.bin / name).write_text(text, encoding="utf-8")
        (self.bin / name).chmod(0o755)

    def material(self, *, key_id="k1", **changed):
        """The ids that the last render wrote, of the synthetic keys and what is ``changed``, and the settings' key id."""
        self.ids.write_text(key_ids_text(key_ids(MATERIAL | changed)))
        if hasattr(self, "env"):
            self.env["ENCRYPTION_KEY_ID"] = key_id

    def key(self, value):
        """The key file alone: as when its content does not fit the ids beside it."""
        (self.secrets / "BACKUP_ENCRYPTION_KEY").write_text(value + "\n")

    def server(self, sysid=SYSID, timeline=1, archiver="t"):
        (self.state / "server").write_text(f"{sysid}|{timeline}|{archiver}\n")

    def base_image(self, start, timeline=1, end=None):
        """What the next pg_basebackup writes; it starts in WAL segment ``start`` and ends in the same one, or at ``end``."""
        (self.state / "end").write_text(f"pg_basebackup: write-ahead log end point: {end or f'0/{start:X}000138'}\n")
        label = (f"START WAL LOCATION: 0/{start:X}000028 (file {segment(start, timeline)})\nCHECKPOINT LOCATION: 0/{start:X}000060\n"
                 f"BACKUP METHOD: streamed\nSTART TIMELINE: {timeline}\n")
        _tar(self.state / "image/base.tar.gz", {"backup_label": label.encode(), "PG_VERSION": b"16\n", "postgresql.auto.conf": b"# auto\n",
                                                "row": b"SYNTHETIC-PHI-ROW"})
        _tar(self.state / "image/pg_wal.tar.gz", {segment(start, timeline): b"wal of the base backup"})

    def open_wal(self, n):
        """The segment that Postgres writes at the moment; the archive gets it when it is switched."""
        (self.state / "open").write_bytes(b"\0" * 24 + SYSID.to_bytes(8, "little") + b"SYNTHETIC-PHI-WAL")
        (self.state / "open-name").write_text(segment(n) + "\n")
        return segment(n)

    def data_wal(self, n, *, timeline=1, page=None, sysid=SYSID, text=b"only on the volume", where=None):
        """A segment in pg_wal of the data directory; ``page``: the position its first page is really from."""
        path = (where or self.data / "pg_wal") / segment(n, timeline)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * 8 + ((n if page is None else page) << 24).to_bytes(8, "little") + b"\0" * 8 + sysid.to_bytes(8, "little") + text)
        return path.name

    def commits(self, **times):
        """When the transactions of a segment ended, in seconds before now: commits(s3=100)."""
        (self.state / "commits").write_text("".join(
            f"{segment(int(k[1:]))} {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(time.time() - ago))}.250000\n" for k, ago in times.items()))

    @property
    def replayed(self):
        """What the private server found in /wal-restore, by name, once ``record_replay`` was called."""
        return {f.name: f.read_bytes() for f in (self.state / "replayed").iterdir() if f.is_file()}

    def record_replay(self):
        self._script("pg_ctl", '#!/bin/sh\necho "$*" >> "$STATE/pg_ctl.log"; case "$*" in *start*) rm -rf "$STATE/replayed"; '
                               'cp -r "$STATE/../wal-restore" "$STATE/replayed"\n'
                               'cat "$DATA/postgresql.auto.conf" > "$STATE/auto"; [ ! -e "$STATE/start-fails" ] && rm "$DATA/recovery.signal" ;; esac\n')

    def spool_wal(self, n, *, sysid=SYSID, timeline=1, text=b"SYNTHETIC-PHI-WAL"):
        name = segment(n, timeline)
        (self.spool / name).write_bytes(b"\0" * 24 + sysid.to_bytes(8, "little") + text)
        return name

    def run(self, *cmd, max_file=None, **env):
        """``max_file``: no file can grow beyond so many bytes, as on a full disk."""
        def limit():
            import resource
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_file, max_file))
        return subprocess.run([str(self.bin / cmd[0]), *cmd[1:]], env=self.env | env, stdin=subprocess.DEVNULL,  # noqa: S603
                              capture_output=True, text=True, timeout=60, check=False, preexec_fn=limit if max_file else None)

    def agent(self, **env):
        with (self.root / "agent.log").open("ab") as log:
            proc = subprocess.Popen([str(self.bin / "solace-backup")], env=self.env | env, stdin=subprocess.DEVNULL,  # noqa: S603
                                    stdout=log, stderr=log, start_new_session=True)
        self.agents.append(proc)
        return proc

    def stop(self, proc, sig=signal.SIGTERM):
        if sig == signal.SIGKILL:
            os.killpg(proc.pid, sig)      # a container dies as a whole
        else:
            proc.send_signal(sig)
        return proc.wait(timeout=30)

    @property
    def log(self):
        return (self.root / "agent.log").read_text(encoding="utf-8")

    def until(self, condition, what, timeout=25):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, f"{what}\n{self.log}"
            time.sleep(0.1)

    def cycles(self, n=3):
        """Let the running agent go round ``n`` more times (it asks the server once per cycle)."""
        def asked():
            path = self.state / "psql.log"
            return len(path.read_text().splitlines()) if path.exists() else 0
        start = asked()
        self.until(lambda: asked() >= start + n, "the agent stopped cycling")

    @property
    def bases(self):
        return sorted(f.parent.name for f in self.target.glob("base/*/manifest.json"))

    @property
    def wal(self):
        return sorted(f.name.removesuffix(".gpg") for f in self.target.glob("wal/*") if not f.name.endswith(".part"))

    def stamps(self):
        path = self.textfile / "solace_backup.prom"
        return {k: int(v) for k, v in re.findall(r'^solace_backup_last_success_timestamp_seconds\{store="(\w+)"\} (\d+)$',
                                                 path.read_text(), re.M)} if path.exists() else {}

    def decrypt(self, path, key=KEY):
        (self.root / "k").write_text(key)
        return subprocess.run(["gpg", "--homedir", str(self.gnupg), "--batch", "--quiet", "--no-autostart", "--pinentry-mode", "loopback",  # noqa: S603, S607
                               "--passphrase-file", str(self.root / "k"), "--decrypt", str(path)], capture_output=True, check=True).stdout

    @property
    def gnupg(self):
        d = self.root / "g"
        d.mkdir(mode=0o700, exist_ok=True)
        return d

    def add_base(self, backup_id, start, *, days_old=0.0, timeline=1, sysid=SYSID, key=KEY, end=None):
        """A complete older base backup on the target, made by the script itself and then dated back."""
        self.server(sysid, timeline)
        self.base_image(start, timeline, end)
        self.key(key)
        res = self.run("solace-backup", "base-now", BACKUP_RETENTION_DAYS="99999")      # what the test made before stays
        assert res.returncode == 0, res.stderr
        made, final = self.target / "base" / res.stdout.strip(), self.target / "base" / backup_id
        made.rename(final)
        manifest = json.loads((final / "manifest.json").read_text())
        manifest |= {"backup_id": backup_id, "completed_epoch": int(time.time() - days_old * 86400),
                     "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - days_old * 86400 - 1))}
        (final / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        self.key(KEY)

    def close(self):
        for proc in self.agents:
            if proc.poll() is None:
                self.stop(proc, signal.SIGKILL)


@pytest.fixture
def host(tmp_path_factory):
    h = Host(tmp_path_factory.mktemp("b"))
    yield h
    h.close()


# --- the agent ----------------------------------------------------------------------------------------------------


def test_the_agent_makes_a_base_and_ships_the_wal_encrypted(host):
    name = host.spool_wal(3)
    proc = host.agent()
    host.until(lambda: set(host.stamps()) == {"postgres_base", "postgres_wal"}, "no stamps")
    backup, = host.bases
    assert host.wal == [name] and not (host.spool / name).exists()
    assert {p.name for p in (host.target / "base" / backup).iterdir()} == {"base.tar.gz.gpg", "pg_wal.tar.gz.gpg", "manifest.json"}
    for f in host.target.rglob("*.gpg"):
        assert b"SYNTHETIC-PHI" not in f.read_bytes()
    assert b"SYNTHETIC-PHI-WAL" in host.decrypt(host.target / "wal" / f"{name}.gpg")
    manifest = json.loads((host.target / "base" / backup / "manifest.json").read_text())
    assert (manifest["backup_id"], manifest["system_identifier"], manifest["timeline"], manifest["start_lsn"], manifest["start_wal_segment"], manifest["end_lsn"]) == (
        backup, str(SYSID), 1, "0/2000028", segment(2), "0/2000138")
    assert host.stamps()["postgres_base"] == manifest["completed_epoch"]
    # node-exporter reads the file as nobody, and another writer keeps its own file beside it (CR-13)
    assert stat.S_IMODE((host.textfile / "solace_backup.prom").stat().st_mode) == 0o644
    assert stat.S_IMODE(host.textfile.stat().st_mode) == 0o1777
    assert (host.spool / ".enabled").exists() and not list(host.work.iterdir())
    assert stat.S_IMODE(host.work.stat().st_mode) == 0o700
    assert host.stop(proc) == 0
    for value in (KEY, PASSWORD):
        assert value not in host.log + (host.state / "base.log").read_text() + (host.state / "psql.log").read_text()


def _expiries(host):
    path = host.textfile / "solace_certificates.prom"
    return {k: int(v) for k, v in re.findall(r'^solace_certificate_expiry_timestamp_seconds\{file="([\w.-]+)"\} (\d+)$',
                                             path.read_text(), re.M)} if path.exists() else {}


def _end_of(path):
    return int(x509.load_pem_x509_certificate(path.read_bytes()).not_valid_after_utc.timestamp())


@pytest.mark.parametrize("days", [1, 365, 3645])
def test_the_agent_reports_when_the_certificate_and_its_ca_end(host, days, tmp_path):
    """WS-04.F6: the server is asked for its own, because a renewed file reaches it only with its next start."""
    for name, valid in (("one", days), ("two", days + 5)):
        assert gen_certs.main(["--out", str(tmp_path / name), "--san", "postgres", "--days", str(valid)]) == 0
    shutil.copy(tmp_path / "one/postgres-ca.crt", host.secrets / "postgres-ca.crt")
    shutil.copy(tmp_path / "two/server.crt", host.state / "server.crt")
    host.agent()
    host.until(lambda: len(_expiries(host)) == 2, "no dates")
    assert _expiries(host) == {"postgres-ca.crt": _end_of(tmp_path / "one/postgres-ca.crt"),
                               "server.crt": _end_of(tmp_path / "two/server.crt")}
    assert stat.S_IMODE((host.textfile / "solace_certificates.prom").stat().st_mode) == 0o644


def _own_certificate(end):
    """A CA that somebody brought along: another name, and an end that needs the longer form of a time."""
    key, name = ec.generate_private_key(ec.SECP256R1()), x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Synthetic CA")])
    return (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(7)
            .not_valid_before(datetime(2026, 1, 1, tzinfo=UTC)).not_valid_after(end).sign(key, hashes.SHA256())
            .public_bytes(serialization.Encoding.PEM))


@pytest.mark.parametrize("end", [datetime(2049, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2051, 2, 3, 4, 5, 6, tzinfo=UTC)])
def test_a_ca_that_ends_after_2049_is_read_too(host, end):
    (host.secrets / "postgres-ca.crt").write_bytes(_own_certificate(end))
    host.agent()
    host.until(lambda: _expiries(host), "no dates")
    assert _expiries(host)["postgres-ca.crt"] == int(end.timestamp())


def test_a_certificate_that_cannot_be_read_counts_as_ended(host):
    """Nobody would hear of its end: 0 fires the alert, and a missing line would not."""
    (host.secrets / "postgres-ca.crt").write_text("synthetic CA\n")
    (host.state / "server.crt").write_text("-----BEGIN CERTIFICATE-----\nbm90IG9uZQ==\n-----END CERTIFICATE-----\n")
    host.agent()
    host.until(lambda: len(_expiries(host)) == 2, "no dates")
    assert _expiries(host) == {"postgres-ca.crt": 0, "server.crt": 0}
    assert "a certificate cannot be read" in host.log


def test_a_server_that_does_not_show_its_certificate_is_no_reason_for_silence(host):
    (host.secrets / "postgres-ca.crt").write_bytes(_own_certificate(datetime(2030, 1, 1, tzinfo=UTC)))
    (host.state / "server.crt").write_bytes(_own_certificate(datetime(2029, 1, 1, tzinfo=UTC)))
    (host.state / "no-file-right").touch()
    host.agent()
    host.until(lambda: len(_expiries(host)) == 2, "no dates")
    assert _expiries(host) == {"postgres-ca.crt": int(datetime(2030, 1, 1, tzinfo=UTC).timestamp()), "server.crt": 0}
    (host.state / "no-file-right").unlink()      # and it is asked again at once, not an hour later
    host.until(lambda: _expiries(host)["server.crt"] == int(datetime(2029, 1, 1, tzinfo=UTC).timestamp()), "not asked again")


def test_a_server_without_tls_has_no_certificate_to_report(host):
    host.agent()
    host.until(lambda: _expiries(host), "no dates")
    host.cycles()
    assert set(_expiries(host)) == {"postgres-ca.crt"}


@pytest.mark.parametrize("environment,mode", [("development", "prefer"), ("test", "prefer"), ("staging", "verify-full"),
                                              ("production", "verify-full"), ("", "verify-full"), ("Production", "verify-full")])
def test_only_dev_and_test_may_connect_without_verified_tls(host, environment, mode):
    assert host.run("solace-backup", "base-now", ENVIRONMENT=environment).returncode == 0
    assert {line.rsplit("PGSSLMODE=", 1)[1] for f in ("psql.log", "base.log") for line in (host.state / f).read_text().splitlines()} == {mode}


def test_a_clean_stop_ships_the_rest_and_the_next_start_makes_a_new_base(host):
    # without the agent nothing empties the spool, so a clean stop ends the archiving; the WAL of the gap is lost for
    # recovery, so the old base alone would silently end there
    proc = host.agent(BACKUP_WAL_PUSH_SECONDS="600")
    host.until(lambda: "postgres_base" in host.stamps(), "no base")
    late = host.spool_wal(4)
    assert host.stop(proc) == 0
    assert late in host.wal and not (host.spool / ".enabled").exists() and (host.spool / ".tail").exists()
    first = host.bases
    host.agent()
    host.until(lambda: len(host.bases) == 2, "no base after the gap")
    assert host.bases[0] == first[0] and not (host.spool / ".tail").exists()


def _archive(host, render, name, path=None):
    """What Postgres does with a finished segment of its pg_wal; it keeps the segment when this fails."""
    command, = (c.removeprefix("archive_command=") for c in render("strict").services["postgres"]["command"] if c.startswith("archive_command="))
    done = subprocess.run(["sh", "-c", command.replace("/wal-spool", str(host.spool)).replace("%p", str(host.data / "pg_wal" / name))  # noqa: S603, S607
                           .replace("%f", name)], capture_output=True, text=True, check=False, env={"PATH": path or os.environ["PATH"]})
    return done.returncode


@pytest.mark.parametrize("state,limit", [(None, 0), (".tail", 16), (".enabled", 20)])
def test_the_archive_command_has_a_limit_while_nobody_empties_the_spool(host, render, state, limit):
    # Postgres removes a finished segment once this command succeeds, so after a stop of the agent nothing may be dropped
    # that the rest of the stack writes while it stops; and without an agent the disk must not fill
    if state:
        (host.spool / state).write_text("16\n")
    # Postgres archives a segment twice after a crash. Without an agent nobody would clear the first copy away, and a
    # command that fails for ever keeps all WAL on the database's disk
    for n in [*range(20)] + ([3] if state == ".tail" else []):
        assert _archive(host, render, host.data_wal(n)) == 0
    assert sorted(p.name for p in host.spool.iterdir() if p.name != state) == [segment(n) for n in range(limit)]


def test_a_backlog_leaves_room_for_what_is_written_after_a_stop(host, render):
    # the target was full for hours, so the spool holds more than the limit already when the operator stops the stack
    (host.target / "wal").write_text("nothing can be shipped\n")
    proc = host.agent(BACKUP_WAL_PUSH_SECONDS="600")
    host.until(lambda: "postgres_base" in host.stamps(), "no base")
    backlog = {host.spool_wal(n) for n in range(2, 32)} | {host.open_wal(32)}
    assert host.stop(proc) == 0 and "WAL is left in the spool" in host.log
    for n in range(40, 60):
        assert _archive(host, render, host.data_wal(n)) == 0
    assert {f.name for f in host.spool.glob("[0-9]*")} == backlog | {segment(n) for n in range(40, 56)}


@pytest.mark.parametrize("content", ["", "\n", "x\n", "0\n"])
def test_a_limit_that_cannot_be_read_never_drops_wal(host, render, content):
    # a full disk or a power cut left the file without its number; success without a copy would let Postgres remove the segment
    (host.spool / ".tail").write_text(content)
    names = [host.data_wal(n) for n in range(20)]
    assert [_archive(host, render, name) for name in names] == [0] * 20
    assert sorted(f.name for f in host.spool.glob("[0-9]*")) == names
    host._script("cp", "#!/bin/sh\nexit 1\n")
    assert _archive(host, render, host.data_wal(20), path=host.env["PATH"]) != 0


def test_a_stop_on_a_full_disk_never_drops_wal(host, render):
    # the number for the archive_command cannot be written: the file is created, and stays empty
    host._script("sync", '#!/bin/sh\ncase "$*" in *.tail*) : >"$1"; echo "No space left on device" >&2; exit 1 ;; esac\n'
                         f'exec {shutil.which("sync")} "$@"\n')
    proc = host.agent()
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamps")
    assert host.stop(proc) == 0 and "error: cannot write to the volume pg_wal_spool" in host.log
    assert sorted(f.name for f in host.spool.glob(".*")) == [".enabled"]     # as after a crash: a copy that fails is repeated
    names = [host.data_wal(n) for n in range(40, 60)]
    assert [_archive(host, render, name) for name in names] == [0] * 20
    host.agent()
    host.until(lambda: set(names) <= set(host.wal), "the WAL after the stop was not shipped")
    host.cycles()
    assert len(host.bases) == 1                      # no gap, so no new base backup


def test_a_clean_stop_ships_the_segment_that_is_still_open(host):
    # it is not finished, so it is in no spool yet; the stop of the whole stack ends the agent before Postgres
    proc = host.agent(BACKUP_WAL_PUSH_SECONDS="600")
    host.until(lambda: "postgres_base" in host.stamps(), "no base")
    last = host.open_wal(4)
    assert host.stop(proc) == 0
    assert last in host.wal and "the spool is empty" in host.log and "error" not in host.log


@pytest.mark.parametrize("fault", ["postgres-is-gone", "archiver-hangs"])
def test_a_stop_that_leaves_changes_behind_says_so_in_time(host, fault):
    proc = host.agent(BACKUP_WAL_PUSH_SECONDS="600")
    host.until(lambda: "postgres_base" in host.stamps(), "no base")
    last = host.open_wal(4)
    if fault == "postgres-is-gone":
        (host.state / "server").unlink()
    else:
        (host.state / fault).touch()
    began = time.monotonic()
    assert host.stop(proc) == 0 and time.monotonic() - began < 40      # docker kills it after 60
    assert "only on its own volume" in host.log and last not in host.wal and not (host.spool / ".enabled").exists()


def test_a_gap_is_remembered_by_an_agent_that_is_killed_before_it_is_closed(host):
    proc = host.agent()
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamps")
    assert host.stop(proc) == 0                       # the gap starts here
    before, stamp = host.bases, host.stamps()["postgres_wal"]
    host._script("pg_basebackup", "#!/bin/sh\n" + STUBS["pg_basebackup"] + "\n[ -e \"$STATE/once\" ] || { touch \"$STATE/once\"; sleep 60; }\n[ ! -e \"$STATE/base-fails\" ]\n")
    proc = host.agent()
    host.until(lambda: (host.state / "once").exists(), "no base backup after the gap")
    host.stop(proc, signal.SIGKILL)
    time.sleep(1.1)
    (host.state / "base-fails").touch()
    host.agent()
    host.until(lambda: "base backup failed" in host.log, "the gap was forgotten")
    host.cycles()
    assert host.stamps()["postgres_wal"] == stamp     # and no stamp hides it
    (host.state / "base-fails").unlink()
    host.until(lambda: len(host.bases) == 2, "no base after the gap")
    host.until(lambda: host.stamps()["postgres_wal"] > stamp, "the gap is never closed")
    host.until(lambda: not (host.spool / ".gap").exists(), "the gap stays")
    assert host.bases[0] == before[0]


def test_a_gap_in_the_bucket_is_remembered_by_an_agent_that_is_killed(host):
    proc = host.agent(**S3)
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamps")
    assert host.stop(proc) == 0
    stamp = host.stamps()["postgres_wal"]
    # only the base backups fail to arrive, so the bucket has the WAL of both sides and nothing that spans the gap
    host._script("aws", '#!/bin/sh\necho "$*" >> "$STATE/aws.log"; case "$*" in */base*) [ ! -e "$STATE/aws-fails" ] ;; esac\n')
    (host.state / "aws-fails").touch()
    proc = host.agent(**S3)
    host.until(lambda: len(host.bases) == 2 and "upload of base to S3 failed" in host.log, "no base after the gap")
    host.cycles()
    host.stop(proc, signal.SIGKILL)
    time.sleep(1.1)
    host.agent(**S3)
    host.cycles(4)
    assert host.stamps()["postgres_wal"] == stamp
    (host.state / "aws-fails").unlink()
    host.until(lambda: host.stamps()["postgres_wal"] > stamp, "no stamp after the upload")
    assert len(host.bases) == 2


def test_archiving_that_stops_during_a_base_backup_needs_another_one(host):
    # the WAL of the first base has the gap in it, so only a base that starts after the gap closes it
    host._script("pg_basebackup", "#!/bin/sh\n" + STUBS["pg_basebackup"] + "\n[ -e \"$STATE/go\" ] || { touch \"$STATE/once\"; "
                 "until [ -e \"$STATE/go\" ]; do sleep 0.1; done; }\n")
    host.agent()
    host.until(lambda: (host.state / "once").exists(), "no base backup started")
    (host.spool / ".enabled").unlink()
    host.until(lambda: (host.spool / ".enabled").exists(), "the archiving stays off")
    host.cycles(1)
    assert host.bases == []
    time.sleep(1.1)
    (host.state / "go").touch()
    host.until(lambda: len(host.bases) == 2 and "postgres_wal" in host.stamps(), "the first base closed a gap that it contains")


def test_a_base_that_began_before_the_gap_does_not_close_it(host):
    # `base-now` of an operator runs across a restart of the agent, and the agent's own base backup fails
    host.add_base("20260101T000000Z", 2)
    path = host.target / "base/20260101T000000Z/manifest.json"
    manifest = json.loads(path.read_text()) | {"completed_epoch": int(time.time()) + 3600, "started_at": "2026-01-01T00:00:00Z"}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    (host.state / "base-fails").touch()
    host.agent()
    host.until(lambda: "base backup failed" in host.log, "no base after the gap")
    host.cycles(9)
    assert "postgres_wal" not in host.stamps()


def test_a_crash_leaves_no_gap_and_needs_no_new_base(host):
    proc = host.agent()
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamps")
    host.stop(proc, signal.SIGKILL)
    waiting = host.spool_wal(5)          # Postgres goes on archiving
    host.agent()
    host.until(lambda: waiting in host.wal, "the waiting segment was not shipped")
    host.cycles()
    assert len(host.bases) == 1


def test_a_crash_in_a_base_backup_leaves_no_lock_and_no_plaintext(host):
    host._script("pg_basebackup", "#!/bin/sh\n" + STUBS["pg_basebackup"] + "\n[ -e \"$STATE/once\" ] || { touch \"$STATE/once\"; sleep 60; }\n")
    proc = host.agent()
    host.until(lambda: (host.state / "once").exists(), "no base backup started")
    host.stop(proc, signal.SIGKILL)
    assert list(host.work.iterdir()) and (host.target / ".base.lock").is_dir()
    host.agent()
    host.until(lambda: "postgres_base" in host.stamps(), "the lock of the dead agent was not removed")
    host.until(lambda: not (host.target / ".base.lock").exists(), "the new run kept its lock")
    assert not list(host.work.iterdir())


def test_a_stop_in_a_base_backup_ends_it_at_once(host):
    # otherwise docker kills the agent, and the lock and the plaintext stay
    host._script("pg_basebackup", "#!/bin/sh\n" + STUBS["pg_basebackup"] + "\ntouch \"$STATE/once\"; exec sleep 60\n")
    proc = host.agent()
    host.until(lambda: (host.state / "once").exists(), "no base backup started")
    began = time.monotonic()
    assert host.stop(proc) == 0 and time.monotonic() - began < 15
    assert not list(host.work.iterdir()) and not (host.target / ".base.lock").exists() and not list(host.target.glob("base/*"))


def test_the_log_says_why_postgres_does_not_answer(host):
    (host.state / "server").unlink()
    host.agent()
    host.until(lambda: "psql: error: synthetic reason" in host.log, "no reason in the log")
    host.cycles()
    assert host.log.count("synthetic reason") == 1      # not every 30 seconds


@pytest.mark.parametrize("change", ["timeline", "key", "interval"])
def test_a_base_that_no_longer_serves_is_replaced(host, change):
    proc = host.agent()
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamps")
    host.stop(proc, signal.SIGKILL)       # .enabled stays, so only the change can ask for a new base
    if change == "timeline":              # after a restore
        host.server(timeline=2)
        host.base_image(5, timeline=2)
    elif change == "key":                 # the WAL gets the new key; the old base would need both
        host.key("another-synthetic-key-" + "z" * 26)
    time.sleep(1.1)
    host.agent(BACKUP_BASE_INTERVAL_SECONDS="1" if change == "interval" else "86400")
    host.until(lambda: len(host.bases) >= 2, "no new base")
    assert ("00000002.history" in host.wal) == (change == "timeline")
    if change == "timeline":
        host.until(lambda: (host.target / "wal/00000002.history.gpg").exists(), "no history file")
        assert host.decrypt(host.target / "wal/00000002.history.gpg") == (host.state / "history").read_bytes()


def test_another_clusters_target_is_left_alone(host):
    # WAL names repeat after `down -v`: a new cluster would replace the good WAL of the old one
    host.add_base("20260101T000000Z", 2)
    (host.target / "wal").mkdir(exist_ok=True)
    before = {p: p.read_bytes() for p in host.target.rglob("*") if p.is_file()}
    (host.textfile / "solace_backup.prom").unlink()
    (host.spool / ".enabled").touch()
    host.server(OTHER)
    name = host.spool_wal(3, sysid=OTHER)
    proc = host.agent()
    host.until(lambda: "another database cluster" in host.log, "no complaint")
    host.cycles()
    refused = host.run("solace-backup", "base-now")
    assert refused.returncode == 1 and "another database cluster" in refused.stderr and not refused.stdout
    host.stop(proc)
    assert {p: p.read_bytes() for p in host.target.rglob("*") if p.is_file()} == before
    assert host.stamps() == {} and (host.spool / name).exists()
    assert not (host.spool / ".enabled").exists()      # and the spool does not fill the disk


def test_wal_of_another_cluster_in_the_spool_is_never_shipped(host):
    # only postgres_data was recreated, and the spool still holds a segment of the old cluster
    left = host.spool_wal(7, sysid=OTHER)
    good = host.spool_wal(3)
    host.agent()
    host.until(lambda: good in host.wal, "nothing shipped")
    host.cycles()
    assert host.wal == [good] and (host.spool / left).exists()
    assert "postgres_wal" not in host.stamps() and left in host.log


def test_an_archived_segment_is_never_replaced_by_another(host):
    name = host.spool_wal(3)
    host.agent()
    host.until(lambda: name in host.wal, "nothing shipped")
    kept = (host.target / "wal" / f"{name}.gpg").read_bytes()
    host.spool_wal(3)                         # Postgres archives a segment twice after a crash
    host.until(lambda: not (host.spool / name).exists(), "the same segment blocks the archiver")
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamp")
    host.spool_wal(3, text=b"something else")
    host.until(lambda: "differs" in host.log, "no complaint")
    host.cycles()
    stamp = host.stamps()["postgres_wal"]
    time.sleep(2.1)
    assert host.stamps()["postgres_wal"] == stamp
    assert (host.spool / name).exists() and (host.target / "wal" / f"{name}.gpg").read_bytes() == kept


def test_a_wal_stamp_needs_an_answering_server_that_archives(host):
    host.server(archiver="f")                 # a failed archive command, or a postgres without the archive settings
    host.agent()
    host.until(lambda: "postgres_base" in host.stamps(), "no base")
    host.cycles()
    assert "postgres_wal" not in host.stamps()
    query = next(line for line in (host.state / "psql.log").read_text().splitlines() if "pg_stat_archiver" in line)
    assert "archive_mode" in query and "archive_command" in query
    (host.state / "server").unlink()          # Postgres is gone: what it archived before still leaves the host
    last = host.spool_wal(4)
    host.until(lambda: last in host.wal, "the last segment was not shipped")
    host.cycles()
    assert "postgres_wal" not in host.stamps()
    host.server()                             # an idle database writes no WAL, and is still fine
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamp for an idle database")


def test_a_failed_base_backup_is_never_counted(host):
    (host.state / "base-fails").touch()
    host.agent()
    host.until(lambda: "base backup failed" in host.log, "no complaint")
    host.until(lambda: not (host.target / ".base.lock").exists(), "the lock stays")
    host.cycles()
    assert host.stamps() == {} and host.bases == [] and not list(host.work.iterdir())
    assert not list((host.target / "base").glob("*"))
    (host.state / "base-fails").unlink()      # it tries again by itself
    host.until(lambda: len(host.bases) == 1 and "postgres_base" in host.stamps(), "no retry")


def test_a_run_that_was_cut_off_is_no_backup(host):
    host.add_base("20260101T000000Z", 2)
    broken = host.target / "base/20260102T000000Z"
    broken.mkdir()
    (broken / "base.tar.gz.gpg").write_bytes(b"half")
    latest = host.run("solace-backup", "latest")
    assert latest.stdout == "20260101T000000Z\n" and "20260102T000000Z" in latest.stderr


# --- S3 -----------------------------------------------------------------------------------------------------------

S3 = {"BACKUP_S3_URI": "s3://synthetic-bucket/pg/", "BACKUP_KMS_KEY_ID": "synthetic-key-id"}


def test_the_upload_is_encrypted_never_deletes_and_brings_the_manifest_last(host):
    name = host.spool_wal(3)
    host.agent(**S3)
    host.until(lambda: set(host.stamps()) == {"postgres_base", "postgres_wal"}, "no stamps")
    calls = (host.state / "aws.log").read_text().splitlines()
    assert name in host.wal and calls
    for call in calls:
        assert call.startswith("s3 sync ") and "--sse aws:kms --sse-kms-key-id synthetic-key-id" in call, call
        assert "--only-show-errors" in call and "--exclude *.part" in call and "--delete" not in call, call
    base = [c for c in calls if " s3://synthetic-bucket/pg/base " in c]
    assert "--exclude */manifest.json" in base[0] and "--exclude */manifest.json" not in base[1]
    assert any(" s3://synthetic-bucket/pg/wal " in c for c in calls)


def test_nothing_is_stamped_until_the_upload_worked(host):
    (host.state / "aws-fails").touch()
    host.agent(**S3)
    host.until(lambda: len(host.bases) == 1, "no base")
    host.cycles()
    assert host.stamps() == {} and "upload" in host.log
    (host.state / "aws-fails").unlink()
    host.until(lambda: set(host.stamps()) == {"postgres_base", "postgres_wal"}, "no stamps after the upload")
    assert len(host.bases) == 1               # the upload is repeated, not the backup


def test_base_now_fails_when_the_upload_fails(host):
    (host.state / "aws-fails").touch()
    res = host.run("solace-backup", "base-now", **S3)
    assert res.returncode == 1 and res.stdout == "" and host.stamps() == {}


# --- settings -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("env,named", [({"BACKUP_S3_URI": "s3://b"}, "BACKUP_KMS_KEY_ID"), ({"BACKUP_S3_URI": "b", "BACKUP_KMS_KEY_ID": "k"}, "BACKUP_S3_URI"),
                                       ({"BACKUP_RETENTION_DAYS": "0"}, "BACKUP_RETENTION_DAYS"),
                                       ({"BACKUP_RETENTION_DAYS": "x"}, "BACKUP_RETENTION_DAYS"),
                                       ({"BACKUP_BASE_INTERVAL_SECONDS": ""}, "BACKUP_BASE_INTERVAL_SECONDS")])
def test_unsafe_settings_stop_the_agent(host, env, named):
    res = host.run("solace-backup", **env)
    assert res.returncode == 1 and named in res.stderr and not (host.spool / ".enabled").exists()


@pytest.mark.parametrize("command", [("solace-backup",), ("solace-backup", "base-now"), ("solace-restore",)])
@pytest.mark.parametrize("key", [None, "", " \t"])
def test_an_empty_or_missing_key_is_refused(host, command, key):
    # gpg would encrypt with an empty passphrase without a word
    host.add_base("20260101T000000Z", 2)
    host.key(key or "")
    if key is None:
        (host.secrets / "BACKUP_ENCRYPTION_KEY").unlink()
    res = host.run(*command)
    assert res.returncode == 1 and "BACKUP_ENCRYPTION_KEY" in res.stderr
    assert not list(host.data.iterdir()) and not (host.spool / ".enabled").exists()


@pytest.mark.parametrize("command", [("solace-backup", "nonsense"), ("solace-backup", "base-now", "x"), ("solace-restore", "--nonsense"),
                                     ("solace-restore", "--timeline"), ("solace-restore", "--timeline", "0"), ("solace-restore", "--timeline", "x"),
                                     ("solace-restore", "--backup-id"), ("solace-restore", "--backup-id", "../../etc"),
                                     ("solace-restore", "--target-time", "yesterday"),
                                     ("solace-restore", "--target-time", "2026-12-25T01:02:03Z'; x"),
                                     ("solace-restore", "--target-time", "2026-12-25T01:02:03+01:00"),
                                     ("solace-backup-cli",), ("solace-backup-cli", "nonsense"), ("solace-backup-cli", "status", "x"),
                                     ("solace-backup-cli", "age-metric"), ("solace-backup-cli", "age-metric", "soon"),
                                     ("solace-backup-cli", "age-metric", "-5"), ("solace-backup-cli", "backup-now", "x"),
                                     ("solace-backup-cli", "restore-latest", "--wipe"),
                                     ("solace-backup-cli", "restore-latest", "--accept-loss"),
                                     ("solace-backup-cli", "restore-latest", "--accept-key-mismatch")])
def test_a_bad_command_is_a_usage_error(host, command):
    res = host.run(*command)
    assert res.returncode == 64 and "usage:" in res.stderr


# --- pruning ------------------------------------------------------------------------------------------------------


def test_pruning_keeps_what_the_oldest_kept_base_needs(host):
    host.add_base("20260101T000000Z", 2, days_old=40)
    host.add_base("20260110T000000Z", 5, days_old=20)
    host.add_base("20260120T000000Z", 9, days_old=1)
    wal = host.target / "wal"
    wal.mkdir(exist_ok=True)
    old = [segment(2), segment(4), segment(4) + ".00000028.backup"]
    kept = [segment(5), segment(6), segment(9), segment(6, 2), "00000002.history"]
    for name in old + kept:
        (wal / f"{name}.gpg").write_bytes(b"x")
    host.base_image(12)
    assert host.run("solace-backup", "base-now").returncode == 0
    assert host.bases[:2] == ["20260110T000000Z", "20260120T000000Z"] and len(host.bases) == 3
    assert host.wal == sorted(kept)


def test_pruning_never_removes_the_last_base(host):
    host.add_base("20260101T000000Z", 2, days_old=400)
    (host.target / "wal").mkdir(exist_ok=True)
    (host.target / "wal" / f"{segment(2)}.gpg").write_bytes(b"x")
    (host.state / "base-fails").touch()
    assert host.run("solace-backup", "base-now").returncode == 1
    assert host.bases == ["20260101T000000Z"] and host.wal == [segment(2)]


@pytest.mark.parametrize("fault", ["aws-fails", "base-fails"])
def test_expired_backups_go_also_while_the_new_one_fails(host, fault):
    # a target full of them has no room for the new one, and an erased account must be gone after 35 days (D-24)
    host.add_base("20260101T000000Z", 2, days_old=50)
    host.add_base("20260102T000000Z", 5, days_old=49)
    host.add_base("20260110T000000Z", 9, days_old=1)
    (host.target / "wal").mkdir(exist_ok=True)
    for n in (2, 9):
        (host.target / "wal" / f"{segment(n)}.gpg").write_bytes(b"x")
    (host.state / fault).touch()
    res = host.run("solace-backup", "base-now", **S3)
    assert res.returncode == 1 and res.stdout == ""
    assert host.bases[0] == "20260110T000000Z" and len(host.bases) == (2 if fault == "aws-fails" else 1)
    assert host.wal == [segment(9)] and not (host.target / ".base.lock").exists()


def test_the_last_expired_backup_goes_with_the_first_new_one_even_if_the_upload_fails(host):
    host.add_base("20260101T000000Z", 2, days_old=40)
    (host.state / "aws-fails").touch()
    assert host.run("solace-backup", "base-now", **S3).returncode == 1
    assert len(host.bases) == 1 and host.bases != ["20260101T000000Z"]


def test_the_expired_backups_of_another_cluster_are_not_ours_to_remove(host):
    host.add_base("20260101T000000Z", 2, days_old=50)
    host.add_base("20260102T000000Z", 5, days_old=49)
    host.server(OTHER)
    assert host.run("solace-backup", "base-now").returncode == 1
    assert host.bases == ["20260101T000000Z", "20260102T000000Z"]


# --- the lock (WS-03.16) ------------------------------------------------------------------------------------------


def test_base_backups_wait_for_each_other(host):
    lock = host.target / ".base.lock"
    lock.mkdir()
    proc = subprocess.Popen([str(host.bin / "solace-backup"), "base-now"], env=host.env, stdout=subprocess.PIPE,  # noqa: S603
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        time.sleep(2)
        assert proc.poll() is None and host.bases == []
        shutil.rmtree(lock)
        out, _ = proc.communicate(timeout=30)
        assert proc.returncode == 0 and host.bases == [out.strip()] and not lock.exists()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate(timeout=10)


def test_an_abandoned_lock_is_broken_and_logged(host):
    lock = host.target / ".base.lock"
    lock.mkdir()
    old = time.time() - 6 * HOUR - 60
    os.utime(lock, (old, old))
    res = host.run("solace-backup", "base-now")
    assert res.returncode == 0 and "lock" in res.stderr and not lock.exists()


# --- restore ------------------------------------------------------------------------------------------------------


def _wal(host, *names, key=KEY, text=None):
    """WAL files on the target, encrypted by the script's own cipher settings."""
    (host.target / "wal").mkdir(exist_ok=True)
    (host.root / "k").write_text(key)
    for name in names:
        subprocess.run(["gpg", "--homedir", str(host.gnupg), "--batch", "--no-autostart", "--s2k-count", "65536",  # noqa: S603, S607
                        "--pinentry-mode", "loopback", "--passphrase-file", str(host.root / "k"), "--symmetric", "-o", str(host.target / "wal" / f"{name}.gpg")],
                       input=(text or f"content of {name}").encode(), capture_output=True, check=True)


def test_restore_takes_the_newest_complete_base_and_its_wal(host):
    host.add_base("20260101T000000Z", 2, days_old=2)
    host.add_base("20260102T000000Z", 5, days_old=1)
    (host.target / "base/20260103T000000Z").mkdir()
    # timeline 2 began inside segment 7: what timeline 1 wrote there and later was left behind by that restore
    _wal(host, segment(3), segment(5), segment(6), segment(7), segment(8), segment(7, 2), segment(6) + ".partial")
    _wal(host, "00000002.history", text="1\t0/7000028\tno recovery target specified\n")
    # the private server sees the WAL while it runs; the directory is empty again afterwards
    host.record_replay()
    res = host.run("solace-restore")
    assert res.returncode == 0, res.stderr
    assert re.fullmatch(r"restore_seconds=\d+ backup_id=20260102T000000Z recovered_to=2026-12-25T03:00:00Z\n", res.stdout)
    assert sorted(host.replayed) == sorted([segment(5), segment(6), segment(7, 2), "00000002.history"])
    assert (host.data / "row").read_bytes() == b"SYNTHETIC-PHI-ROW" and (host.data / "pg_wal" / segment(5)).exists()
    assert stat.S_IMODE(host.data.stat().st_mode) == 0o700 and not list(host.replay.iterdir())
    start = (host.state / "pg_ctl.log").read_text()
    for setting in ("listen_addresses=", "archive_mode=off", "recovery_target_timeline=latest", "recovery_target_action=promote"):
        assert setting in start
    # the recovery settings live only on the private server's command line: a restore that dies half-way leaves a
    # recovery.signal without a restore_command, and Postgres refuses to start on it
    assert (host.state / "auto").read_text() == "# auto\n"


@pytest.mark.parametrize("ready", ["0", "1"])
def test_restore_refuses_while_postgres_runs_or_starts(host, ready):
    host.add_base("20260101T000000Z", 2)
    (host.state / "isready").write_text(ready)
    (host.data / "PG_VERSION").write_text("16\n")
    for command in (("solace-restore",), ("solace-restore", "--wipe"), ("solace-backup-cli", "restore-latest")):
        res = host.run(*command)
        assert res.returncode == 2 and "stop postgres first" in res.stderr, command
    assert [p.name for p in host.data.iterdir()] == ["PG_VERSION"]


def test_restore_never_overwrites_a_database_unasked(host):
    host.add_base("20260101T000000Z", 2)
    (host.data / "PG_VERSION").write_text("precious\n")
    for command in (("solace-restore",), ("solace-backup-cli", "restore-latest")):
        res = host.run(*command)
        assert res.returncode == 1 and "--wipe" in res.stderr
        assert (host.data / "PG_VERSION").read_text() == "precious\n"
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 0 and "postgres must be stopped" in res.stderr
    assert (host.data / "PG_VERSION").read_text() == "16\n"


@pytest.mark.parametrize("fault", ["key", "damaged-base", "damaged-wal", "no-backup", "unknown-id"])
def test_wipe_removes_nothing_until_the_whole_backup_could_be_read(host, fault):
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2), segment(3))
    (host.data / "PG_VERSION").write_text("precious\n")
    args = ()
    if fault == "key":
        host.key("wrong-" + "w" * 40)
    elif fault == "damaged-base":
        path = host.target / "base/20260101T000000Z/base.tar.gz.gpg"
        path.write_bytes(path.read_bytes()[:-20])
    elif fault == "damaged-wal":
        path = host.target / f"wal/{segment(3)}.gpg"
        path.write_bytes(path.read_bytes()[:-20])
    elif fault == "no-backup":
        shutil.rmtree(host.target / "base")
    else:
        args = ("--backup-id", "20250101T000000Z")
    res = host.run("solace-restore", "--wipe", *args)
    assert res.returncode == 1 and res.stdout == "", res.stderr
    assert (host.data / "PG_VERSION").read_text() == "precious\n" and not list(host.replay.iterdir())
    if fault == "damaged-wal":
        assert segment(3) in res.stderr       # a recovery that stops there in silence would lose what follows


def test_an_unreadable_old_history_file_does_not_stop_a_restore(host):
    # history files are kept for ever, so one can be older than the last key rotation; only a newer timeline matters
    host.add_base("20260101T000000Z", 5, timeline=2)
    _wal(host, "00000002.history", key="an-older-key-" + "o" * 30)
    assert host.run("solace-restore").returncode == 0
    shutil.rmtree(host.data)
    host.data.mkdir()
    _wal(host, "00000003.history", key="an-older-key-" + "o" * 30)
    res = host.run("solace-restore")
    assert res.returncode == 1 and "00000003.history" in res.stderr


def test_a_target_time_picks_the_newest_base_before_it(host):
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.add_base("20260102T000000Z", 5, days_old=1)
    _wal(host, *map(segment, range(2, 7)))
    host.commits(s3=2.5 * 86400, s4=1.5 * 86400)
    moment = _ago(2 * 86400)
    res = host.run("solace-restore", "--target-time", moment)
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout, res.stderr
    assert f"recovery_target_time='{moment[:10]} {moment[11:19]}+00'" in (host.state / "pg_ctl.log").read_text()
    shutil.rmtree(host.data)
    host.data.mkdir()
    early = host.run("solace-restore", "--target-time", "2020-01-01T00:00:00Z")
    assert early.returncode == 1 and "no complete base backup that was finished by" in early.stderr and not list(host.data.iterdir())


def test_a_failed_recovery_says_so_and_leaves_nothing_that_starts(host):
    host.add_base("20260101T000000Z", 2)
    (host.state / "start-fails").touch()
    res = host.run("solace-restore")
    assert res.returncode == 1 and res.stdout == "" and "--wipe" in res.stderr
    assert (host.data / "recovery.signal").exists() and not list(host.replay.iterdir())


def _ago(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds))


def _last_commit(host):
    return (host.state / "commits").read_text().splitlines()[-1].split(" ", 1)[1]


def _old_database(host):
    (host.data / "PG_VERSION").write_text("precious\n")


def _untouched(host):
    return (host.data / "PG_VERSION").read_text() == "precious\n" and not list(host.replay.iterdir())


def test_a_base_that_ended_after_the_target_time_is_refused(host):
    # Postgres would find out only after the old database is gone
    host.add_base("20260101T000000Z", 2, days_old=1)
    _old_database(host)
    res = host.run("solace-restore", "--wipe", "--backup-id", "20260101T000000Z", "--target-time", _ago(2 * 86400))
    assert res.returncode == 1 and "finished after the target time" in res.stderr and _untouched(host)


def test_wal_that_waits_in_the_spool_is_replayed_too(host):
    # the agent was dead, or the target full: the finished WAL is on the same host, and the new timeline would leave it behind
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2), segment(3))
    waiting = [host.spool_wal(n) for n in (3, 4, 5)]
    host.spool_wal(6, sysid=OTHER)
    (host.spool / (segment(6) + ".part")).write_bytes(b"half")
    host.record_replay()
    before = sorted(p.name for p in host.spool.iterdir())
    res = host.run("solace-backup-cli", "restore-latest")
    assert res.returncode == 0, res.stderr
    assert sorted(host.replayed) == [segment(2), *waiting] and b"SYNTHETIC-PHI-WAL" in host.replayed[segment(5)]
    assert host.replayed[segment(3)] == f"content of {segment(3)}".encode()       # the archived one counts
    assert segment(6) in res.stderr and sorted(p.name for p in host.spool.iterdir()) == before


def test_wipe_replays_what_only_the_old_database_has(host):
    # its last segments were never archived; Postgres also keeps old segments there under the names it will need next
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2), segment(3))
    _old_database(host)
    host.data_wal(3)
    last = [host.data_wal(4), host.data_wal(5)]
    host.data_wal(6, page=2)
    host.data_wal(7, sysid=0)
    host.record_replay()
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 0, res.stderr
    assert sorted(n for n in host.replayed if n != "kept") == [segment(2), segment(3), *last]
    assert host.replayed[segment(3)] == f"content of {segment(3)}".encode() and b"only on the volume" in host.replayed[segment(5)]
    assert _kept(host) == last and "are kept" in res.stderr       # still the only copy; the agent ships it


def test_a_full_restore_can_be_followed_by_one_to_an_earlier_moment(host):
    # the operator finds a mistake of the last hours only in the restored data, and a second loss can come before the next base backup
    last = _crashed_database(host, 3, 4, 5, s2=2.9 * 86400, s3=2.5 * 86400, s4=1.5 * 86400, s5=86400)
    assert host.run("solace-restore", "--wipe").returncode == 0 and _kept(host) == last
    _wal(host, "00000002.history", text="1\t0/6000000\tx\n")
    host.record_replay()
    res = host.run("solace-restore", "--wipe", "--timeline", "1", "--target-time", _ago(2 * 86400))
    assert res.returncode == 0 and {segment(2), *last[:2]} <= set(host.replayed), res.stderr
    res = host.run("solace-restore", "--wipe")        # the second loss: the line goes over timeline 1
    assert res.returncode == 0 and {segment(2), *last} <= set(host.replayed), res.stderr
    assert _kept(host) == last


def test_a_failed_wipe_keeps_what_only_the_old_database_had_for_the_next_try(host):
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2))
    _old_database(host)
    host.data_wal(3)
    host.record_replay()
    (host.state / "start-fails").touch()
    for _ in range(2):                                # the second time the data directory is the one of a failed restore
        res = host.run("solace-restore", "--wipe")
        assert res.returncode == 1 and "is kept" in res.stderr
        assert [p.name for p in host.replay.rglob("*") if p.is_file()] == [segment(3)]
        host.data_wal(3, text=b"what a base backup brings along, cut short")
    (host.state / "start-fails").unlink()
    shutil.rmtree(host.data)                          # also into a new volume
    host.data.mkdir()
    res = host.run("solace-restore")
    assert res.returncode == 0 and b"only on the volume" in host.replayed[segment(3)], res.stderr
    assert _kept(host) == [segment(3)]


NEW_KEY = "another-synthetic-key-" + "z" * 26


def _damage(host, name):
    path = host.target / f"wal/{name}.gpg"
    path.write_bytes(path.read_bytes()[:-20])


def test_the_good_copy_of_a_damaged_archived_file_is_never_deleted(host):
    last = _crashed_database(host, 3, 4)
    _wal(host, last[0])
    _damage(host, last[0])
    host.record_replay()
    (host.state / "start-fails").touch()
    for _ in range(2):
        res = host.run("solace-restore", "--wipe")
        assert res.returncode == 1 and "the recovery failed" in res.stderr and _kept(host) == last, res.stderr
    (host.state / "start-fails").unlink()
    assert host.run("solace-restore", "--wipe").returncode == 0
    assert b"only on the volume" in host.replayed[last[0]] and _kept(host) == last
    # the agent never replaces an archived segment by itself, but it says so, and ships the good copy once the other is moved away
    host.base_image(6, timeline=2)
    host.server(timeline=2)
    host.agent()
    host.until(lambda: _kept(host) == last[:1], "the kept WAL was not shipped")
    host.until(lambda: f"the archived {last[0]} differs" in host.log, "nothing in the log")
    (host.target / f"wal/{last[0]}.gpg").unlink()
    host.until(lambda: not list(host.replay.iterdir()), "the good copy was not shipped")
    assert b"only on the volume" in host.decrypt(host.target / f"wal/{last[0]}.gpg")


def test_a_damaged_archived_file_after_the_target_time_keeps_its_good_copy(host):
    # this restore never opens it, so only a look at the target shows that the local copy is still needed
    last = _crashed_database(host, 3, 4, 5, s2=2.9 * 86400, s3=1.5 * 86400, s4=1.4 * 86400, s5=86400)
    _wal(host, *last)
    _damage(host, last[2])
    res = host.run("solace-restore", "--wipe", "--target-time", _ago(2 * 86400))
    assert res.returncode == 0 and _kept(host) == [last[2]], res.stderr


def test_the_good_copy_of_a_damaged_history_file_is_never_deleted(host):
    host.add_base("20260101T000000Z", 2)
    _wal(host, *map(segment, (2, 3, 4)), segment(5, 2), segment(6, 2))
    _wal(host, "00000002.history", text=FORKS["00000002.history"])
    _damage(host, "00000002.history")
    _old_database(host)
    host.data_wal(6, timeline=2)
    (host.data / "pg_wal/00000002.history").write_text(FORKS["00000002.history"])
    host.record_replay()
    (host.state / "start-fails").touch()
    for _ in range(2):                               # the second time it is the only file that was kept
        res = host.run("solace-restore", "--wipe")
        assert res.returncode == 1 and "the recovery failed" in res.stderr and _kept(host) == ["00000002.history"], res.stderr
    (host.state / "start-fails").unlink()
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 0 and segment(6, 2) in host.replayed and _kept(host) == ["00000002.history"], res.stderr
    # a history file that cannot be read is written again, as that of the present timeline is
    (host.state / "history").write_text(FORKS["00000003.history"])
    host.base_image(7, timeline=3)
    host.server(timeline=3)
    host.agent()
    host.until(lambda: not list(host.replay.iterdir()), "the history file was not shipped")
    assert host.decrypt(host.target / "wal/00000002.history.gpg").decode() == FORKS["00000002.history"]


@pytest.mark.parametrize("fault", ["cluster", "empty"])
def test_a_history_file_that_says_nothing_about_this_database_is_never_kept(host, fault):
    # the agent would put it on the target, and later restores would follow it
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2))
    _old_database(host)
    host.data_wal(3, sysid=OTHER if fault == "cluster" else SYSID)
    (host.data / "pg_wal/00000005.history").write_text(FORKS["00000002.history"] if fault == "cluster" else "")
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 0 and _kept(host) == ([] if fault == "cluster" else [segment(3)]), res.stderr


def test_what_was_kept_of_another_cluster_is_never_mixed_in(host):
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2))
    host.data_wal(3, sysid=OTHER, where=host.replay / "kept")
    (host.replay / "kept/00000002.history").write_text(FORKS["00000002.history"])
    host.record_replay()
    res = host.run("solace-restore")
    assert res.returncode == 0 and list(host.replayed) == [segment(2)], res.stderr


@pytest.mark.parametrize("where", ["target", "spool", "history"])
def test_a_full_disk_is_never_taken_for_a_damaged_or_a_missing_file(host, where):
    # --accept-loss would delete the old database and restore only what came before the moment in which the disk was full
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2))
    big = "x" * 200_000
    if where == "target":
        _wal(host, segment(3), text=big)
    elif where == "spool":
        host.spool_wal(3, text=big.encode())
    else:
        _wal(host, "00000002.history", text=f"1\t0/5000028\t{big}\n")
    _old_database(host)
    for args in ((), ("--accept-loss",)):
        res = host.run("solace-restore", "--wipe", *args, max_file=100_000)
        assert res.returncode == 1 and res.stdout == "" and _untouched(host), res.stderr
        assert "cannot write" in res.stderr and "pg_wal_restore" in res.stderr and "Nothing was changed" in res.stderr
        for wrong in ("cannot be decrypted", "is missing", "--accept-loss does that"):
            assert wrong not in res.stderr
    if where != "history":
        assert host.run("solace-restore", "--wipe").returncode == 0


def _kept(host):
    return sorted(f.name for f in host.replay.glob("kept/*"))


def _crashed_database(host, *segments, **commits):
    """An old database whose segments from 3 on were never archived."""
    host.add_base("20260101T000000Z", 2, days_old=3)
    _wal(host, segment(2))
    _old_database(host)
    host.commits(**commits)
    return [host.data_wal(n) for n in segments]


def test_a_restore_to_a_point_in_time_keeps_what_it_left_behind(host):
    # the time was too early, and what comes after it is nowhere else
    last = _crashed_database(host, 3, 4, 5, s2=2.9 * 86400, s3=2.5 * 86400, s4=1.5 * 86400, s5=86400)
    res = host.run("solace-restore", "--wipe", "--target-time", _ago(2 * 86400))
    assert res.returncode == 0 and _kept(host) == last and "are kept" in res.stderr, res.stderr
    shutil.rmtree(host.data)
    host.data.mkdir()
    host.record_replay()
    res = host.run("solace-restore", "--target-time", _ago(1.2 * 86400))      # the second try reaches the later change
    assert res.returncode == 0 and set(host.replayed) == {segment(2), *last}, res.stderr
    assert host.run("solace-restore", "--wipe").returncode == 0
    assert _kept(host) == last                       # replayed, but the target still lacks it


def test_an_accepted_loss_keeps_what_came_after_the_hole(host):
    last = _crashed_database(host, 4, 5)
    res = host.run("solace-restore", "--wipe", "--accept-loss")
    assert res.returncode == 0 and _kept(host) == last, res.stderr


def test_an_older_timeline_keeps_what_the_present_one_had(host):
    _crashed_database(host)
    late = host.data_wal(5, timeline=2)
    (host.data / "pg_wal/00000002.history").write_text("1\t0/3000000\tx\n")
    res = host.run("solace-restore", "--wipe", "--timeline", "1")
    assert res.returncode == 0 and _kept(host) == ["00000002.history", late], res.stderr


def test_what_a_restore_kept_goes_once_it_is_on_the_target(host):
    last = _crashed_database(host, 3, 4, s2=2.9 * 86400, s3=1.5 * 86400, s4=86400)
    assert host.run("solace-restore", "--wipe", "--target-time", _ago(2 * 86400)).returncode == 0 and _kept(host) == last
    _wal(host, last[0])
    assert host.run("solace-restore", "--wipe", "--target-time", _ago(2 * 86400)).returncode == 0
    assert _kept(host) == [last[1]]


def test_the_agent_ships_what_a_restore_kept(host):
    # plaintext that no retention would ever remove
    last = _crashed_database(host, 3, 4, s2=2.9 * 86400, s3=1.5 * 86400, s4=86400)
    assert host.run("solace-restore", "--wipe", "--target-time", _ago(2 * 86400)).returncode == 0
    present = host.data_wal(9, timeline=2, where=host.replay / "kept")       # a restore that was cut off before the wipe
    (host.state / "server").unlink()
    host.agent()
    host.until(lambda: "waiting" in host.log, "no cycle")
    host.cycles()
    assert _kept(host) == [*last, present] and set(host.wal) == {segment(2)}  # Postgres is down, so a restore may be reading them
    host.base_image(6, timeline=2)
    host.server(timeline=2)
    host.until(lambda: _kept(host) == [present], "the kept WAL was not shipped")
    assert {"00000002.history", segment(2), *last} == set(host.wal)
    assert b"only on the volume" in host.decrypt(host.target / f"wal/{last[1]}.gpg")
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamp")
    assert _kept(host) == [present]                  # it still grows under the same name


def test_a_target_time_needs_only_the_wal_up_to_it(host):
    # what comes after a rotation has another key, and all WAL of a month does not fit beside the database
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.add_base("20260103T000000Z", 6, days_old=1, key=NEW_KEY)
    _wal(host, segment(2), segment(3), segment(4))
    _wal(host, segment(6), segment(7), key=NEW_KEY)
    host.commits(s2=2.9 * 86400, s3=1.9 * 86400, s4=1.8 * 86400)
    host.record_replay()
    moment = _ago(2 * 86400)
    res = host.run("solace-restore", "--target-time", moment)
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout, res.stderr
    assert sorted(host.replayed) == [segment(2), segment(3)]
    assert f"recovery_target_time='{moment[:10]} {moment[11:19]}+00'" in (host.state / "pg_ctl.log").read_text()


def test_a_target_time_before_a_quiet_night_is_reached_at_the_next_base(host):
    # no transaction ends between that time and the next base backup, and Postgres calls a target it never meets an error
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.add_base("20260103T000000Z", 4, days_old=1, key=NEW_KEY)
    _wal(host, segment(2), segment(3))
    _wal(host, segment(4), segment(5), key=NEW_KEY)
    host.commits(s2=2.9 * 86400, s5=0.5 * 86400)
    host.record_replay()
    res = host.run("solace-restore", "--target-time", _ago(2 * 86400))
    assert res.returncode == 0, res.stderr
    assert sorted(host.replayed) == [segment(2), segment(3)] and "recovery_target_time=" not in (host.state / "pg_ctl.log").read_text()


def test_a_target_time_that_no_change_follows_is_refused_before_the_wipe(host):
    host.add_base("20260101T000000Z", 2, days_old=3)
    _wal(host, segment(2), segment(3))
    host.commits(s2=2 * 86400)
    _old_database(host)
    res = host.run("solace-restore", "--wipe", "--target-time", _ago(86400))
    assert res.returncode == 1 and "later than the last archived change" in res.stderr and _untouched(host)
    assert _last_commit(host) in res.stderr           # and it says which change that is


@pytest.mark.parametrize("fault", ["missing", "unreadable", "later-base"])
def test_a_hole_in_the_wal_is_refused_before_the_wipe(host, fault):
    # the replay ends at the hole without a word, and what follows is lost
    host.add_base("20260101T000000Z", 2, days_old=2)
    args = ("--backup-id", "20260101T000000Z")
    _wal(host, segment(2), segment(3))
    host.commits(s2=100000, s3=90000)
    if fault == "missing":
        _wal(host, segment(5), segment(6))
    elif fault == "unreadable":
        _wal(host, segment(4), segment(5), key=NEW_KEY)
    else:                                             # nothing later in wal/, but a later base proves that there was more
        host.add_base("20260102T000000Z", 6, days_old=0.5)
    _old_database(host)
    host.record_replay()
    res = host.run("solace-restore", "--wipe", *args)
    assert res.returncode == 1 and res.stdout == "" and _untouched(host)
    assert segment(4) in res.stderr and "--accept-loss" in res.stderr and _last_commit(host) in res.stderr
    res = host.run("solace-restore", "--wipe", "--accept-loss", *args)
    assert res.returncode == 0 and segment(4) in res.stderr, res.stderr
    assert sorted(n for n in host.replayed if n != "kept") == [segment(2), segment(3)]


def test_a_hole_after_the_target_time_does_not_matter(host):
    host.add_base("20260101T000000Z", 2, days_old=2)
    _wal(host, segment(2), segment(3), segment(6))
    host.commits(s3=80000)
    assert host.run("solace-restore", "--target-time", _ago(90000)).returncode == 0


def test_the_wal_that_a_base_brings_along_is_no_hole(host):
    # `backup-now` without the agent: nothing archived the segments of the base backup itself
    _tar(host.state / "image/pg_wal.tar.gz", {segment(n): b"wal of the base backup" for n in (2, 3)})
    image = (host.state / "image/pg_wal.tar.gz").read_bytes()
    host._script("pg_basebackup", "#!/bin/sh\n" + STUBS["pg_basebackup"].replace("\n[", '; cp "$STATE/wal.tar.gz" "$2/pg_wal.tar.gz"\n['))
    (host.state / "wal.tar.gz").write_bytes(image)
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(3), segment(4))
    res = host.run("solace-restore")
    assert res.returncode == 0, res.stderr


# timeline 2 began in the middle of segment 5, timeline 3 at the start of segment 8
FORKS = {"00000002.history": "1\t0/5000028\tbefore 2026-01-01\n", "00000003.history": "1\t0/5000028\tx\n\n2\t0/8000000\tx\n"}


def test_a_restore_follows_the_line_of_the_newest_timeline(host):
    host.add_base("20260101T000000Z", 2, days_old=5)
    host.add_base("20260102T000000Z", 6, days_old=4)              # of the part of timeline 1 that the restore left behind
    _wal(host, *map(segment, range(2, 8)), segment(5, 2), segment(6, 2), segment(7, 2), segment(8, 3))
    for name, text in FORKS.items():
        _wal(host, name, text=text)
    host.record_replay()
    res = host.run("solace-restore")
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout and "20260102T000000Z is not on the way" in res.stderr
    line = [segment(2), segment(3), segment(4), segment(5, 2), segment(6, 2), segment(7, 2), segment(8, 3)]
    assert sorted(n for n in host.replayed if "history" not in n) == line
    _old_database(host)
    res = host.run("solace-restore", "--wipe", "--backup-id", "20260102T000000Z")
    assert res.returncode == 1 and "--timeline 1" in res.stderr and _untouched(host)
    res = host.run("solace-restore", "--wipe", "--timeline", "1")
    assert res.returncode == 0 and " backup_id=20260102T000000Z " in res.stdout, res.stderr
    assert sorted(n for n in host.replayed if len(n) == 24) == [segment(6), segment(7)]
    assert "recovery_target_timeline=current" in (host.state / "pg_ctl.log").read_text().splitlines()[-2]
    assert {"00000002.history", "00000003.history"} <= set(host.replayed)      # else the new timeline takes their number
    res = host.run("solace-restore", "--wipe", "--timeline", "2")
    assert res.returncode == 0 and "recovery_target_timeline=2 " in (host.state / "pg_ctl.log").read_text().splitlines()[-2]
    assert host.run("solace-restore", "--wipe", "--timeline", "4").returncode == 1


def test_a_timeline_whose_first_wal_was_never_shipped_is_a_hole(host):
    # timeline 2 began in the middle of segment 5, so the changes before that are known to have existed
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2), segment(3), segment(4), segment(5))
    _wal(host, "00000002.history", text=FORKS["00000002.history"])
    res = host.run("solace-restore")
    assert res.returncode == 1 and segment(5, 2) in res.stderr and "--timeline 1" in res.stderr
    assert host.run("solace-restore", "--timeline", "1").returncode == 0


def test_a_base_that_was_still_running_where_its_timeline_ended_is_never_used(host):
    # the mistake came during the nightly base backup, and the restore went back to a time before it
    host.add_base("20260101T000000Z", 2, days_old=2)
    host.add_base("20260102T000000Z", 4, days_old=1, end="0/5000138")
    _wal(host, *map(segment, range(2, 7)), segment(5, 2))
    _wal(host, "00000002.history", text=FORKS["00000002.history"])       # in the middle of segment 5, before 0/5000138
    _old_database(host)
    res = host.run("solace-restore", "--wipe", "--backup-id", "20260102T000000Z")
    assert res.returncode == 1 and "not on the way to timeline 2" in res.stderr and _untouched(host)
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout, res.stderr
    assert " backup_id=20260102T000000Z " in host.run("solace-restore", "--wipe", "--timeline", "1").stdout


@pytest.mark.parametrize("end,used", [("0/5000028", True), ("0/5000029", False)])
def test_a_base_may_end_exactly_where_its_timeline_ended(host, end, used):
    host.add_base("20260101T000000Z", 4, end=end)
    _wal(host, segment(4), segment(5, 2))
    _wal(host, "00000002.history", text=FORKS["00000002.history"])
    assert (host.run("solace-restore").returncode == 0) == used


def test_a_base_without_a_known_end_is_no_backup(host):
    (host.state / "end").write_text("pg_basebackup: base backup completed\n")
    res = host.run("solace-backup", "base-now")
    assert res.returncode == 1 and "the manifest" in res.stderr and host.bases == []


def test_a_failed_recovery_names_the_base_before_it(host):
    # a repeat with the same one fails again
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.add_base("20260102T000000Z", 3, days_old=2)
    host.add_base("20260103T000000Z", 4, days_old=1)
    _wal(host, *map(segment, range(2, 6)))
    (host.state / "start-fails").touch()
    res = host.run("solace-restore")
    assert res.returncode == 1 and "--backup-id 20260102T000000Z" in res.stderr
    res = host.run("solace-restore", "--wipe", "--backup-id", "20260101T000000Z")
    assert res.returncode == 1 and "--backup-id" not in res.stderr


def test_an_older_timeline_is_followed_as_far_as_it_is_known_to_have_gone(host):
    # timeline 1 went on into segment 5, which nobody has: the first restore replayed more than this one could
    host.add_base("20260101T000000Z", 2, days_old=2)
    _wal(host, segment(2), segment(3), segment(5, 2))
    _wal(host, "00000002.history", text=FORKS["00000002.history"])
    host.commits(s2=100000, s3=90000)
    _old_database(host)
    res = host.run("solace-restore", "--wipe", "--timeline", "1")
    assert res.returncode == 1 and segment(4) in res.stderr and "--accept-loss" in res.stderr and _untouched(host)
    _wal(host, segment(4))
    res = host.run("solace-restore", "--wipe", "--timeline", "1")
    assert res.returncode == 1 and segment(5) in res.stderr and _untouched(host)
    assert host.run("solace-restore", "--wipe", "--timeline", "1", "--accept-loss").returncode == 0
    _wal(host, segment(5))
    assert host.run("solace-restore", "--wipe", "--timeline", "1").returncode == 0


def test_a_history_that_cannot_be_read_still_takes_its_number(host):
    # after a rotation the history file of a later restore has the new key; the old backups need the old one
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2))
    _wal(host, "00000003.history", text=FORKS["00000003.history"], key=NEW_KEY)
    host.record_replay()
    res = host.run("solace-restore")
    assert res.returncode == 1 and "--timeline" in res.stderr
    res = host.run("solace-restore", "--timeline", "1")
    assert res.returncode == 0 and set(host.replayed) == {segment(2), "00000002.history", "00000003.history"}, res.stderr


def test_a_timeline_that_only_the_old_database_knows_is_never_dropped_unasked(host):
    # restored, started without the agent, changed, and restored again
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2), segment(3), segment(4))
    _old_database(host)
    host.data_wal(5, timeline=2)
    (host.data / "pg_wal/00000002.history").write_text(FORKS["00000002.history"])
    host.record_replay()
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 1 and "--timeline 2" in res.stderr and _untouched(host)
    res = host.run("solace-restore", "--wipe", "--timeline", "2")
    assert res.returncode == 0 and segment(5, 2) in host.replayed, res.stderr


@pytest.mark.parametrize("place", ["target", "spool"])
def test_wal_of_a_timeline_without_its_history_is_never_passed_over(host, place):
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2), segment(3))
    if place == "target":
        _wal(host, segment(4, 2))
    else:
        host.spool_wal(4, timeline=2)
    res = host.run("solace-restore")
    assert res.returncode == 1 and ("00000002.history is missing" if place == "target" else "timeline 2, which the target does not know") in res.stderr
    assert not list(host.data.iterdir())
    host.record_replay()
    assert host.run("solace-restore", "--timeline", "1").returncode == 0
    assert set(host.replayed) == {segment(2), segment(3), "00000002.history"}


def test_a_data_directory_with_another_history_is_never_mixed_in(host):
    # the copy of an old drill: its timeline 2 is not the one of the target
    host.add_base("20260101T000000Z", 2)
    _wal(host, segment(2), segment(3), segment(4), segment(5, 2))
    _wal(host, "00000002.history", text=FORKS["00000002.history"])
    _old_database(host)
    host.data_wal(6, timeline=2)
    (host.data / "pg_wal/00000002.history").write_text("1\t0/3000028\tanother restore\n")
    host.record_replay()
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 1 and "--accept-loss" in res.stderr and _untouched(host)
    res = host.run("solace-restore", "--wipe", "--accept-loss")
    assert res.returncode == 0 and segment(5, 2) in host.replayed and segment(6, 2) not in host.replayed, res.stderr


def test_a_damaged_manifest_is_no_backup(host):
    host.add_base("20260101T000000Z", 2)
    host.add_base("20260102T000000Z", 3)
    path = host.target / "base/20260102T000000Z/manifest.json"
    path.write_text(path.read_text().replace('"0/3000028"', '""'))
    res = host.run("solace-restore")
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout and "20260102T000000Z is damaged" in res.stderr



# --- key ids (MVP-350) --------------------------------------------------------------------------------------------

MASTER, AUDIT = MATERIAL["ENCRYPTION_MASTER_KEY"], MATERIAL["AUDIT_HMAC_KEY"]
NEW = "another-" + "n" * 40
DATA_KEYS = [n for n in KEY_MATERIAL if not n.startswith(("AUTH_", "SERVICE_TOKEN_")) and not n.endswith("_RETIRED_KEYS_JSON")]
MISMATCH = "key material does not match backup manifest: "


def _refused_names(res):
    assert res.returncode == 3 and res.stdout == "", res.stderr
    line, = (line for line in res.stderr.splitlines() if MISMATCH in line)
    return set(line.split(MISMATCH, 1)[1].split(". ", 1)[0].split(", "))


def _refused(host, *args):
    """The names that a restore over an existing database refuses; it has to leave everything as it was."""
    (host.data / "PG_VERSION").write_text("precious\n")
    names = _refused_names(host.run("solace-restore", "--wipe", *args))
    assert (host.data / "PG_VERSION").read_text() == "precious\n" and not list(host.replay.iterdir())
    return names


def test_a_manifest_names_the_keys_and_holds_none(host):
    host.material(ENCRYPTION_RETIRED_KEYS_JSON=json.dumps({"k0": NEW}), key_id="k1")
    backup = host.run("solace-backup", "base-now").stdout.strip()
    text = (host.target / "base" / backup / "manifest.json").read_text()
    manifest = json.loads(text)
    assert manifest["key_ids"] == json.loads(host.ids.read_text()) and manifest["encryption_key_id"] == "k1"
    assert manifest["key_ids"]["retired"][0].startswith("ENCRYPTION_MASTER_KEY/k0/")
    assert not [n for n, v in MATERIAL.items() if v and v in text] and NEW not in text


@pytest.mark.parametrize("fault", ["missing", "empty", "{}", "cut off", "cut off after a line", "no master key", "no backup key", "a value", "no key id", "a key as the key id"])
@pytest.mark.parametrize("command", [("solace-backup",), ("solace-backup", "base-now")])
def test_no_backup_without_the_ids_of_its_keys(host, command, fault):
    # nobody could tell later which keys such a backup needs
    text, key_id = host.ids.read_text(), "k1"
    if fault == "missing":
        host.ids.unlink()
    elif fault == "no key id":
        key_id = ""
    elif fault == "a key as the key id":
        key_id = "oops" * 16
    else:
        host.ids.write_text({"empty": "", "{}": "{}\n", "cut off": text[:len(text) // 2],
                             "cut off after a line": "".join(text.splitlines(keepends=True)[:-1]),
                             "no master key": key_ids_text(key_ids(MATERIAL | {"ENCRYPTION_MASTER_KEY": ""})),
                             "no backup key": key_ids_text(key_ids(MATERIAL | {"BACKUP_ENCRYPTION_KEY": ""})),
                             "a value": text.replace('"retired"', '"X": "oops-synthetic",\n  "retired"')}[fault])
    res = host.run(*command, ENCRYPTION_KEY_ID=key_id)
    assert res.returncode == 1 and ("ENCRYPTION_KEY_ID" if "key id" in fault else KEY_IDS_FILE) in res.stderr and "oops" not in res.stderr
    assert not (host.spool / ".enabled").exists() and not (host.target / "base").exists()


@pytest.mark.parametrize("change", [{"ENCRYPTION_MASTER_KEY": NEW, "ENCRYPTION_RETIRED_KEYS_JSON": json.dumps({"k1": MASTER}), "key_id": "k2"},
                                    {"BACKUP_ENCRYPTION_KEY": NEW}, {"key_id": "k2"}, {}], ids=["master", "backup", "id", "none"])
def test_a_rotation_ends_with_a_base_backup_under_the_new_keys(host, change):
    proc = host.agent()
    host.until(lambda: "postgres_wal" in host.stamps(), "no stamps")
    host.stop(proc, signal.SIGKILL)       # .enabled stays, so only the keys can ask for a new base
    host.material(**change)
    time.sleep(1.1)
    host.agent()
    if not change:
        host.cycles()
        assert len(host.bases) == 1
        return
    host.until(lambda: len(host.bases) == 2, "no new base")
    manifest = json.loads((host.target / "base" / host.bases[1] / "manifest.json").read_text())
    assert manifest["key_ids"] == json.loads(host.ids.read_text()) and manifest["encryption_key_id"] == host.env["ENCRYPTION_KEY_ID"]
    assert "other keys" in host.log


@pytest.mark.parametrize("name", DATA_KEYS)
def test_a_restore_without_a_key_that_the_data_needs_is_refused(host, name):
    host.add_base("20260101T000000Z", 2)
    host.material(**{name: NEW})
    assert _refused(host) == {name}
    (host.data / "PG_VERSION").unlink()
    assert _refused_names(host.run("solace-backup-cli", "restore-latest")) == {name}
    res = host.run("solace-restore", "--accept-key-mismatch")
    assert res.returncode == 0 and name in res.stderr and "--accept-key-mismatch" in res.stderr


def test_a_new_signing_key_is_only_reported(host):
    # no stored data needs it: a compromise replaces it, and the backups of before must still open
    host.add_base("20260101T000000Z", 2)
    host.material(AUTH_PRIVATE_KEY_PEM=NEW, **{"SERVICE_TOKEN_PRIVATE_KEY_PEM.safety-service": NEW})
    res = host.run("solace-restore")
    assert res.returncode == 0, res.stderr
    assert "AUTH_PRIVATE_KEY_PEM, SERVICE_TOKEN_PRIVATE_KEY_PEM.safety-service" in res.stderr and MISMATCH not in res.stderr


DELETED_KEYS = ("FERNET_FIELD_KEY", "FERNET_TOKEN_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY")


def _name_the_deleted_keys(host, backup_id):
    """The manifest as a release before WS-12.13 wrote it: that one still had the three keys."""
    path = host.target / "base" / backup_id / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["key_ids"] = dict.fromkeys(DELETED_KEYS, "0" * 16) | manifest["key_ids"]
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def test_a_key_that_was_deleted_unused_is_only_reported(host):
    """WS-12.13: no render can bring it back. A refusal would leave --accept-key-mismatch alone, which waives every other key too."""
    host.add_base("20260101T000000Z", 2)
    _name_the_deleted_keys(host, "20260101T000000Z")
    res = host.run("solace-restore")
    assert res.returncode == 0 and MISMATCH not in res.stderr, res.stderr
    line, = (line for line in res.stderr.splitlines() if DELETED_KEYS[0] in line)
    assert ", ".join(DELETED_KEYS) in line and "No stored data needs" in line


def test_a_deleted_key_hides_no_key_that_the_data_needs(host):
    host.add_base("20260101T000000Z", 2)
    _name_the_deleted_keys(host, "20260101T000000Z")
    host.material(ENCRYPTION_SEARCH_HASH_SALT=NEW)
    assert _refused(host) == {"ENCRYPTION_SEARCH_HASH_SALT"}


ROTATED = {"ENCRYPTION_MASTER_KEY": NEW, "ENCRYPTION_RETIRED_KEYS_JSON": json.dumps({"k1": MASTER}), "key_id": "k2",
           "AUDIT_HMAC_KEY": NEW, "AUDIT_HMAC_RETIRED_KEYS_JSON": json.dumps([AUDIT])}


@pytest.mark.parametrize("change,names", [
    ({}, set()),                                                                         # the rotation of the runbook
    ({"ENCRYPTION_RETIRED_KEYS_JSON": "{}"}, {"ENCRYPTION_MASTER_KEY"}),
    ({"AUDIT_HMAC_RETIRED_KEYS_JSON": ""}, {"AUDIT_HMAC_KEY"}),
    # the data key is made from the master key and its id, so the right key under another id opens nothing
    ({"ENCRYPTION_RETIRED_KEYS_JSON": json.dumps({"k9": MASTER})}, {"ENCRYPTION_KEY_ID"})])
def test_a_backup_from_before_a_rotation_needs_the_retired_keys(host, change, names):
    host.add_base("20260101T000000Z", 2)
    host.material(**ROTATED | change)
    if names:
        assert _refused(host) == names
    else:
        assert host.run("solace-restore").returncode == 0


def test_a_changed_key_id_alone_is_refused(host):
    host.add_base("20260101T000000Z", 2)
    host.material(key_id="k2")
    assert _refused(host) == {"ENCRYPTION_KEY_ID"}


def test_the_retired_keys_of_the_backup_are_needed_too(host):
    # rows from before a rotation keep their old key
    host.material(**ROTATED)
    host.add_base("20260101T000000Z", 2)
    host.material(**ROTATED | {"ENCRYPTION_RETIRED_KEYS_JSON": "", "AUDIT_HMAC_RETIRED_KEYS_JSON": "[]"})
    assert _refused(host) == {"ENCRYPTION_RETIRED_KEYS_JSON", "AUDIT_HMAC_RETIRED_KEYS_JSON"}
    host.material(**ROTATED)
    assert host.run("solace-restore", "--wipe").returncode == 0


@pytest.mark.parametrize("fault", ["no ids in the manifest", "no ids on the host", "an empty file on the host"])
def test_a_restore_that_cannot_compare_the_keys_is_refused(host, fault):
    host.add_base("20260101T000000Z", 2)
    if fault == "no ids in the manifest":
        path = host.target / "base/20260101T000000Z/manifest.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"key_ids": {}}, indent=2) + "\n")
    elif fault == "no ids on the host":
        host.ids.unlink()
    else:
        host.ids.write_text("{}\n")
    (host.data / "PG_VERSION").write_text("precious\n")
    res = host.run("solace-restore", "--wipe")
    assert res.returncode == 3 and ("20260101T000000Z" if "manifest" in fault else KEY_IDS_FILE) in res.stderr, res.stderr
    assert (host.data / "PG_VERSION").read_text() == "precious\n"
    assert host.run("solace-restore", "--wipe", "--accept-key-mismatch").returncode == 0


def test_a_wrong_backup_key_is_named_before_anything_is_decrypted(host):
    # the history file cannot be read either; without the ids that was the only message
    host.add_base("20260101T000000Z", 5, timeline=2)
    _wal(host, "00000003.history")
    host.key(NEW)
    host.material(BACKUP_ENCRYPTION_KEY=NEW)
    assert _refused(host) == {"BACKUP_ENCRYPTION_KEY"}


def test_an_older_base_of_the_present_keys_needs_no_key_of_the_newest(host):
    # to a moment before a rotation, with the old secrets rendered again
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.material(BACKUP_ENCRYPTION_KEY=NEW, **ROTATED)
    host.add_base("20260102T000000Z", 5, days_old=1, key=NEW)
    host.material()
    _wal(host, *map(segment, range(2, 7)))
    host.commits(s3=2.5 * 86400, s4=1.5 * 86400)
    assert _refused(host) >= {"BACKUP_ENCRYPTION_KEY", "ENCRYPTION_MASTER_KEY"}
    res = host.run("solace-restore", "--wipe", "--target-time", _ago(2 * 86400))
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout, res.stderr


def test_a_replay_beyond_a_rotation_needs_the_new_keys(host):
    # the older base alone fits this host, but the WAL after the rotation brings rows that only the new master key opens
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.material(**ROTATED)
    host.add_base("20260102T000000Z", 5, days_old=1)
    _wal(host, *map(segment, range(2, 7)))
    host.material()
    assert _refused(host, "--backup-id", "20260101T000000Z") == {"ENCRYPTION_MASTER_KEY", "AUDIT_HMAC_KEY"}
    host.material(**ROTATED)
    assert host.run("solace-restore", "--wipe", "--backup-id", "20260101T000000Z").returncode == 0


def _rotated_at_five(host, **commits):
    """A base in segment 2, a rotation, a base in segment 5 under the new keys two days ago, and the old secrets on this host again."""
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.material(**ROTATED)
    host.add_base("20260102T000000Z", 5, days_old=2)
    host.material()
    _wal(host, *map(segment, range(2, 8)))
    host.commits(**commits)


@pytest.mark.parametrize("stop", [5, 6])
def test_the_segment_in_which_a_replay_stops_counts_too(host, stop):
    # the target time is after the start of the later base, whose segment is replayed up to that time
    _rotated_at_five(host, s4=2.5 * 86400, **{f"s{stop}": 86400})
    assert _refused(host, "--backup-id", "20260101T000000Z", "--target-time", _ago(1.5 * 86400)) == {"ENCRYPTION_MASTER_KEY", "AUDIT_HMAC_KEY"}


@pytest.mark.parametrize("fits", [False, True])
def test_a_restore_that_ends_before_a_base_with_other_keys_says_so(host, fits):
    # the rotation was somewhere before that base; only the operator knows whether it was after the target time
    _rotated_at_five(host, s4=2.2 * 86400)
    if fits:
        host.material(**ROTATED)
    res = host.run("solace-restore", "--target-time", _ago(2.5 * 86400))
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout and MISMATCH not in res.stderr, res.stderr
    notes = [line for line in res.stderr.splitlines() if "20260102T000000Z has other keys: AUDIT_HMAC_KEY, ENCRYPTION_MASTER_KEY" in line]
    assert len(notes) == (0 if fits else 1), res.stderr


def test_a_later_base_that_a_restore_left_behind_asks_for_no_key(host):
    # it is newer than the base, but on the part of timeline 1 that the followed timeline 2 does not hold
    host.add_base("20260101T000000Z", 2, days_old=5)
    host.material(**ROTATED)
    host.add_base("20260102T000000Z", 6, days_old=4)
    host.material()
    _wal(host, *map(segment, range(2, 8)), segment(5, 2), segment(6, 2), segment(7, 2))
    _wal(host, "00000002.history", text=FORKS["00000002.history"])
    res = host.run("solace-restore")
    assert res.returncode == 0 and " backup_id=20260101T000000Z " in res.stdout, res.stderr
    assert MISMATCH not in res.stderr and "has other keys" not in res.stderr


def test_the_backup_key_of_a_later_base_does_not_matter_once_the_wal_was_read(host):
    # the WAL after the rotation of the backup key is still on this host in clear, so the older key is enough
    host.add_base("20260101T000000Z", 2, days_old=3)
    host.material(BACKUP_ENCRYPTION_KEY=NEW)
    host.add_base("20260102T000000Z", 4, days_old=1, key=NEW)
    host.material()
    _wal(host, segment(2), segment(3))
    host.record_replay()
    names = [host.spool_wal(4), host.spool_wal(5)]
    res = host.run("solace-restore", "--backup-id", "20260101T000000Z")
    assert res.returncode == 0 and set(names) <= set(host.replayed), res.stderr


# --- the CLI (WS-03.16) -------------------------------------------------------------------------------------------

ISO = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"


def _metric(host, **stamps):
    text = "".join(f'solace_backup_last_success_timestamp_seconds{{store="{k}"}} {v}\n' for k, v in stamps.items())
    (host.textfile / "solace_backup.prom").write_text(text)


def test_backup_now_reports_the_backup_or_fails(host):
    (host.state / "isready").write_text("0")
    res = host.run("solace-backup-cli", "backup-now")
    assert res.returncode == 0 and re.fullmatch(rf"backup_id={host.bases[0]} completed_at={ISO}\n", res.stdout)
    (host.state / "base-fails").touch()
    res = host.run("solace-backup-cli", "backup-now")
    assert res.returncode == 1 and "backup_id" not in res.stdout


def test_restore_latest_passes_the_summary_and_the_exit_code_through(host):
    assert host.run("solace-backup-cli", "restore-latest").returncode == 1      # no backup at all
    host.add_base("20260101T000000Z", 2)
    (host.target / "base/20260102T000000Z").mkdir()
    res = host.run("solace-backup-cli", "restore-latest")
    assert res.returncode == 0 and re.search(rf"^restore_seconds=\d+ backup_id=20260101T000000Z recovered_to={ISO}$", res.stdout, re.M)
    assert "20260102T000000Z" in res.stderr                                     # the interrupted one, by name
    host._script("solace-restore", "#!/bin/sh\nexit 3\n")
    assert host.run("solace-backup-cli", "restore-latest").returncode == 3


@pytest.mark.parametrize("base,wal,code", [(10, 10, 0), (93500, 1100, 0), (93700, 10, 1), (10, 1300, 1), (None, 10, 1), (10, None, 1)])
def test_status_is_green_only_for_two_fresh_stamps(host, base, wal, code):
    host.add_base("20260101T000000Z", 2)
    (host.spool / ".enabled").touch()
    now = int(time.time())
    _metric(host, **{k: now - v for k, v in (("postgres_base", base), ("postgres_wal", wal)) if v is not None})
    res = host.run("solace-backup-cli", "status")
    assert res.returncode == code
    lines = dict(line.split("=", 1) for line in res.stdout.splitlines())
    assert list(lines) == ["postgres_base_last_success", "postgres_wal_last_success", "latest_backup_id", "backup_target"]
    for store, age in (("base", base), ("wal", wal)):
        assert re.fullmatch("none" if age is None else ISO, lines[f"postgres_{store}_last_success"])
    assert (lines["latest_backup_id"], lines["backup_target"]) == ("20260101T000000Z", "local")
    res = host.run("solace-backup-cli", "status", BACKUP_S3_URI="s3://synthetic")
    assert "backup_target=s3\n" in res.stdout


@pytest.mark.parametrize("fault", [None, "no-backup", "timeline", "cluster", "archiving-off", "gap"])
def test_status_is_red_while_the_newest_base_does_not_serve(host, fault):
    # the stamps stay fresh for 20 minutes after a restore, a restart of the agent or the loss of the target
    host.add_base("20260101T000000Z", 2)
    (host.spool / ".enabled").touch()
    now = int(time.time())
    _metric(host, postgres_base=now - 60, postgres_wal=now - 60)
    control = host.data / "global/pg_control"
    control.parent.mkdir()
    control.write_text(f"pg_control version number:            1300\nDatabase system identifier:           {OTHER if fault == 'cluster' else SYSID}\n"
                       f"Latest checkpoint's TimeLineID:       {2 if fault == 'timeline' else 1}\nLatest checkpoint's PrevTimeLineID:   1\n")
    if fault == "no-backup":
        shutil.rmtree(host.target / "base")
    elif fault == "archiving-off":
        (host.spool / ".enabled").unlink()
    elif fault == "gap":
        (host.spool / ".gap").write_text("base\n")
    res = host.run("solace-backup-cli", "status")
    assert res.returncode == (0 if fault is None else 1), res.stderr
    assert (fault is None) == (res.stderr == "") and len(res.stdout.splitlines()) == 4
    assert ("latest_backup_id=none" in res.stdout) == (fault == "no-backup")


def test_status_without_a_metric_is_stale(host):
    res = host.run("solace-backup-cli", "status")
    assert res.returncode == 1 and res.stdout.startswith("postgres_base_last_success=none\npostgres_wal_last_success=none\n")


def test_age_metric_can_only_make_a_store_older(host):
    now = int(time.time())
    _metric(host, postgres_base=now - 50, postgres_wal=now - 5000)
    res = host.run("solace-backup-cli", "age-metric", "1000")
    assert res.returncode == 0 and re.fullmatch(rf"postgres_base_last_success={ISO} postgres_wal_last_success={ISO}\n", res.stdout)
    stamps = host.stamps()
    assert abs(stamps["postgres_base"] - (now - 1000)) <= 5 and stamps["postgres_wal"] == now - 5000
    assert host.run("solace-backup-cli", "age-metric", "0").returncode == 0 and host.stamps() == stamps
    assert stat.S_IMODE((host.textfile / "solace_backup.prom").stat().st_mode) == 0o644


def test_age_metric_never_invents_a_stamp(host):
    assert host.run("solace-backup-cli", "age-metric", "10").returncode == 1 and host.stamps() == {}
    _metric(host, postgres_base=5)
    res = host.run("solace-backup-cli", "age-metric", "10")
    assert res.returncode == 0 and host.stamps() == {"postgres_base": 5} and "postgres_wal_last_success=none" in res.stdout
