import contextlib, json, os, secrets, shutil, signal, socket, subprocess, sys, tempfile, time
from dataclasses import dataclass
from pathlib import Path
import pytest
import yaml

# portkey-ai (runtime lock) installs a top-level ``tests`` package into site-packages, which
# shadows this repository's ``tests`` namespace package; register this conftest under its repo
# module path so test modules can ``from tests.deploy.conftest import REPO``.
sys.modules.setdefault("tests.deploy.conftest", sys.modules[__name__])
from deploy.env.registry import derive_secrets, load_registry, secret_values_for_render, synthetic_values, write_synthetic_env
from deploy.env.compose_render import (PASSTHROUGH_ENV, container_environment, format_env_file, render_compose_config,
                                       secret_mounts)
from deploy.key_ids import KEY_IDS_FILE, key_ids, key_ids_text, write_key_ids
from scripts.db.images import POSTGRES_IMAGE

REPO = Path(__file__).resolve().parents[2]
PROFILES = {"dev": ["docker-compose.yml"], "strict": ["docker-compose.yml", "docker-compose.prod.yml"]}
DEV_SECRETS_FILE = "docker-compose.secrets.yml"   # dev on generated files instead of the dev-only defaults
# interpolation names the pre-change files still use, so the RED run renders today's compose (removed in WS-03.15)
LEGACY_RENDER_SOURCES = ("JWT_SECRET_KEY", "FIELD_ENCRYPTION_KEY")
_HERE = Path(__file__).resolve().parent
_DOCKER_MISSING = pytest.StashKey[str]()

# A shell starts a background job with SIGINT ignored, and nohup ignores SIGHUP. Every script under test would inherit that
# (no shell can trap a signal that was ignored when it started), and the cases that break a script off would wait for ever.
if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)
if os.name == "posix" and signal.getsignal(signal.SIGHUP) is signal.SIG_IGN:
    signal.signal(signal.SIGHUP, lambda *_: None)  # a script gets the default back; this round goes on, as nohup wants it

def pytest_collection_modifyitems(config, items):
    run = os.environ.get("SOLACE_RUN_DOCKER_TESTS") == "1" or os.environ.get("SOLACE_REQUIRE_REALINFRA") == "1"
    for item in items:
        # this hook sees every collected item; only gate the tests in tests/deploy
        if _HERE not in Path(str(item.path)).resolve().parents:
            continue
        if item.get_closest_marker("realinfra") or item.get_closest_marker("e2e"):
            if not run:
                item.add_marker(pytest.mark.skip(reason="starts containers: set SOLACE_RUN_DOCKER_TESTS=1"))
            elif shutil.which("docker") is None:
                # fail at setup (never xfail or skip), so an opted-in tier cannot pass without docker
                item.stash[_DOCKER_MISSING] = "SOLACE_RUN_DOCKER_TESTS/SOLACE_REQUIRE_REALINFRA set but docker CLI not on PATH"

def pytest_runtest_setup(item):
    reason = item.stash.get(_DOCKER_MISSING, None)
    if reason is not None:
        pytest.fail(reason, pytrace=False)

@dataclass
class Rendered:
    config: dict
    env: dict            # what the caller supplied: the env file plus the values of the secret files
    secret_files: dict   # {source: value} of the files in the rendered SOLACE_SECRETS_DIR ({} in plain dev)
    @property
    def services(self) -> dict:
        return self.config["services"]
    def secret_mounts(self, service) -> dict:
        return secret_mounts(self.config, service)
    def missing_secret_files(self) -> list:
        """The secrets whose file does not exist: compose cannot start a container that mounts one (bind source
        path does not exist; test_mvp_349_dev_secrets.py::test_a_missing_secret_file_stops_compose)."""
        return sorted(n for n, d in self.config["configs"].items() if "file" in d and not Path(d["file"]).is_file())
    def container_env(self, service) -> dict:
        return container_environment(self.config, service)
    def __repr__(self) -> str:  # keep generated values out of assertion reports
        return f"Rendered(services={sorted(self.config.get('services', {}))})"

@pytest.fixture(scope="session")
def registry():
    return load_registry()

@pytest.fixture(scope="session")
def render(registry, tmp_path_factory):
    cache, base = {}, {}
    def _render(profile, *, environment="production", overrides=None, drop=(), fragments=(), profiles=(), env_only=None):
        """``overrides`` of a secret go into its file wherever the stack reads files; ``env_only`` always into the env file."""
        key = (profile, environment, tuple(sorted((overrides or {}).items())), tuple(drop), tuple(fragments), tuple(profiles),
               tuple(sorted((env_only or {}).items())))
        if key not in cache:
            env = dict(base.setdefault((profile, environment), synthetic_values(
                registry, profile=profile, environment=environment, extra_sources=LEGACY_RENDER_SOURCES)))
            env.update(overrides or {})
            for k in drop:
                env.pop(k, None)
            files = {}
            if profile == "strict" or DEV_SECRETS_FILE in fragments:
                files = {k: v for k, v in secret_values_for_render(registry, profile, values=env).items() if k not in drop or not v}
            env_file = {k: v for k, v in env.items() if k not in files} | (env_only or {})
            workdir = Path(tempfile.mkdtemp(dir=tmp_path_factory.getbasetemp()))
            shutil.copytree(REPO / "docker", workdir / "docker")   # the strict checks are files of the repository
            config = render_compose_config(PROFILES[profile] + [f for f in fragments if f == DEV_SECRETS_FILE]
                                           + [f for f in fragments if f != DEV_SECRETS_FILE], env_file, profiles=profiles,
                                           workdir=workdir, secret_files=None if "SOLACE_SECRETS_DIR" in {*drop, *(overrides or {})} else files)
            if (workdir / "secrets").is_dir():   # beside the secrets, as every writer of them does
                (workdir / "secrets" / KEY_IDS_FILE).write_text(key_ids_text(key_ids(files)), encoding="utf-8")
            cache[key] = Rendered(config, env | files, files)
        return cache[key]
    return _render

# --- cfn_template: the staging CloudFormation template as plain data (WS-03.20) ---------------------

class _CfnLoader(yaml.SafeLoader):
    """SafeLoader that turns CloudFormation short tags into their long form; the shared SafeLoader stays untouched."""

def _cfn_tag(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {suffix if suffix in ("Ref", "Condition") else f"Fn::{suffix}": value}

_CfnLoader.add_multi_constructor("!", _cfn_tag)

@pytest.fixture(scope="session")
def cfn_template() -> dict:
    """``infrastructure/aws-staging/solace-staging.yaml``: ``!Ref X`` is ``{"Ref": "X"}``, ``!Tag v`` is ``{"Fn::Tag": v}``."""
    text = (REPO / "infrastructure/aws-staging/solace-staging.yaml").read_text(encoding="utf-8")
    return yaml.load(text, Loader=_CfnLoader)  # noqa: S506  a SafeLoader subclass

# --- compose_project: one throwaway dev-profile stack per test (real infra, WS-03.2) ---------------

COMPOSE_TIMEOUT_SECONDS = 1200   # includes a first build of an image (the hash-locked venv)
UP_WAIT_TIMEOUT_SECONDS = 300
# Host ports the dev file interpolates for the stateful services; each project publishes them on
# free ports so it never collides with a developer's stack or a parallel run (containers and the
# app services' POSTGRES_PORT stay 5432/6379). Compose-only names: no container sees them (memory-service's
# WEAVIATE_PORT and WEAVIATE_GRPC_PORT are literals, not these interpolations).
HOST_PORT_SOURCES = ("POSTGRES_PORT", "REDIS_PORT", "WEAVIATE_PORT", "WEAVIATE_GRPC_PORT")
PROJECT_LABEL = "com.docker.compose.project"

class ComposeProjectError(RuntimeError):
    """A docker compose step of a ComposeProject failed (the message carries compose's stderr tail)."""

def _scrubbed_env() -> dict:
    # the same allow-list as the renders, and the tag of a lane's own images: no other shell variable
    # can override the --env-file
    allowed = {name.upper() for name in PASSTHROUGH_ENV} | {"SOLACE_IMAGE_TAG"}
    return {k: v for k, v in os.environ.items() if k.upper() in allowed}

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]

def _tail(text: str, lines: int = 40) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])

def _read_back(handle) -> str:
    handle.flush()
    handle.seek(0)
    return handle.read().decode("utf-8", errors="replace")

def _row(pairs):
    # json_agg rows keep column order (and duplicate names) as key/value pairs
    return tuple(value for _, value in pairs)

class ComposeProject:
    """A uniquely named compose project, over the dev profile (``docker-compose.yml``) by default.

    Every call runs ``docker compose --project-directory <repo> -p <name> --env-file <env> -f
    <file> ...`` with a scrubbed process environment. Nothing here prints a value. A second
    ComposeProject with the same name and other ``files`` (for example ``PROFILES["strict"]``)
    drives the same project, so it reuses that project's volumes.
    """

    def __init__(self, name: str, env_file: Path, files=None, secrets_dir=None):
        self.name, self.env_file = name, Path(env_file)
        self.secrets_dir = secrets_dir   # the generated files this project mounts; None: the dev defaults
        self.files = list(files or PROFILES["dev"])
        self._docker = shutil.which("docker")
        # compose profiles brought up so far; down() must name them, or it leaves those services behind
        self._profiles: set = set()

    def _cmd(self, args, profiles=()) -> list:
        cmd = [self._docker or "docker", "compose", "--project-directory", str(REPO), "-p", self.name,
               "--env-file", str(self.env_file)]
        for file in self.files:
            cmd += ["-f", str(REPO / file)]
        for profile in profiles:
            cmd += ["--profile", profile]
        return cmd + list(args)

    def _call(self, args, *, profiles=(), timeout=COMPOSE_TIMEOUT_SECONDS) -> subprocess.CompletedProcess:
        # S603: a docker argv list (no shell) built from the test code's own arguments
        return subprocess.run(self._cmd(args, profiles), cwd=REPO, env=_scrubbed_env(), stdin=subprocess.DEVNULL,  # noqa: S603
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, check=False)

    def _check(self, what: str, proc: subprocess.CompletedProcess) -> subprocess.CompletedProcess:
        if proc.returncode != 0:
            raise ComposeProjectError(f"{what} failed (exit {proc.returncode}):\n{_tail(proc.stderr)}")
        return proc

    def up(self, services, *, profiles=(), wait=True) -> None:
        """``up -d --build`` the named services (and their dependencies); ``wait``: until healthy."""
        services = list(services)
        self._profiles.update(profiles)
        args = ["up", "-d", "--build"]
        if wait:
            args += ["--wait", "--wait-timeout", str(UP_WAIT_TIMEOUT_SECONDS)]
        self._check(f"docker compose up {' '.join(services)}", self._call(args + services, profiles=profiles))

    # seconds run() waits for the CLI after removing its one-off container, before it kills it
    run_stop_grace: float = 60

    def run(self, service: str, *args: str, profiles=(), check: bool = True,
            timeout: float = COMPOSE_TIMEOUT_SECONDS) -> subprocess.CompletedProcess:
        """Run a one-shot service (``run --rm --build -T``) with ``args``, or with its own command without any.

        Raises ComposeProjectError when it exits non-zero (``check=False`` returns the exit code instead), and when
        the command has not exited within ``timeout`` seconds (a server that starts instead of failing); the
        fixture's teardown removes the container.

        The CLI's output goes to temporary files, never pipes. On Windows the compose plugin the
        docker CLI starts inherits the output handles and can outlive the CLI; with pipes,
        communicate()'s reader threads then block on EOF and closing a pipe blocks on their lock, so
        run() could hang forever. With files, only the CLI's own exit is awaited, always bounded.
        """
        self._profiles.update(profiles)
        cmd = self._cmd(["run", "--rm", "--build", "-T", service, *args], profiles)
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            # S603: a docker argv list (no shell) built from the test code's own arguments
            proc = subprocess.Popen(cmd, cwd=REPO, env=_scrubbed_env(), stdin=subprocess.DEVNULL,  # noqa: S603
                                    stdout=out, stderr=err)
            try:
                returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                note = self._stop_run(proc, service, grace=self.run_stop_grace)
                raise ComposeProjectError(f"docker compose run {service} did not exit within {timeout}s{note}") from None
            except BaseException:  # e.g. KeyboardInterrupt: never leave the one-off or the CLI running
                self._stop_run(proc, service, grace=5)
                raise
            result = subprocess.CompletedProcess(cmd, returncode, _read_back(out), _read_back(err))
            return self._check(f"docker compose run {service}", result) if check else result

    def _stop_run(self, proc, service: str, *, grace: float) -> str:
        """Stop an unfinished ``run``: remove its one-off container, then reap the CLI with bounded waits.

        Removing the one-off container detaches the CLI; a CLI that has still not exited after
        ``grace`` seconds is killed and reaped (at most 10 s more). Returns a note for the error
        message when even the kill did not end it.
        """
        with contextlib.suppress(Exception):
            ids = self._labelled(["ps", "-a"], f"label=com.docker.compose.service={service}",
                                 "label=com.docker.compose.oneoff=True")
            if ids:
                subprocess.run([self._docker or "docker", "rm", "-f", "-v", *ids], env=_scrubbed_env(),  # noqa: S603
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False)
        try:
            proc.wait(timeout=grace)
            return ""
        except subprocess.TimeoutExpired:
            pass
        with contextlib.suppress(Exception):
            proc.kill()
        try:
            proc.wait(timeout=10)
            return ""
        except subprocess.TimeoutExpired:
            return " (and the CLI did not exit after kill)"

    def exec(self, service: str, *cmd: str) -> str:
        """``exec -T`` a command in a running service; its stdout then stderr, whatever its exit code."""
        proc = self._call(["exec", "-T", service, *cmd], timeout=120)
        return proc.stdout + proc.stderr

    def poll(self, service: str, script: str, *, timeout: float = 120, interval: float = 2) -> bool:
        """True once ``sh -c script`` exits 0 in the running service, False after ``timeout`` seconds."""
        deadline = time.monotonic() + timeout
        while True:
            if self._call(["exec", "-T", service, "sh", "-c", script], timeout=60).returncode == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(interval)

    def psql(self, sql: str) -> list:
        """Rows of one query run as the image superuser on ``solace`` (JSON-typed: bool, int, str, None).

        The query is wrapped as ``SELECT json_agg(q) FROM (<sql>) q``; rows keep the subquery's order.
        """
        # S608: the SQL is the calling test's own literal, run as the superuser on a throwaway stack
        query = f"SELECT coalesce(json_agg(q), '[]'::json) FROM ({sql.strip().rstrip(';')}) AS q"  # noqa: S608
        proc = self._check("psql", self._call(
            ["exec", "-T", "postgres", "psql", "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1",
             "-U", "postgres", "-d", "solace", "-c", query], timeout=120))
        return json.loads(proc.stdout, object_pairs_hook=_row)

    def execute(self, sql: str) -> None:
        """Run statements that return no rows (CREATE, INSERT, ...) as the image superuser on ``solace``."""
        self._check("psql", self._call(["exec", "-T", "postgres", "psql", "-X", "-q", "-v", "ON_ERROR_STOP=1",
                                        "-U", "postgres", "-d", "solace", "-c", sql], timeout=120))

    def call(self, service: str, *cmd: str, timeout: float = 600) -> str:
        """As ``exec``, but the stdout alone, and a failing command raises ComposeProjectError."""
        return self._check(f"{service}: {cmd[0]}", self._call(["exec", "-T", service, *cmd], timeout=timeout)).stdout

    def with_fragments(self, fragments, *, env=None) -> "ComposeProject":
        """Add compose files and settings to THIS project (so ``down`` knows them too) and return it."""
        self.files += [f for f in fragments if f not in self.files]
        with self.env_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(format_env_file(env or {}))
        return self

    def with_regenerated_secrets(self, keep=(), *, values=None, env=None) -> "ComposeProject":
        """The SAME project (its volumes and containers) on a fresh host: a new secrets directory in which every generated
        value is new, except the files named in ``keep`` and the ``values`` given; ``env``: changed settings."""
        from deploy.env.generate_dev_env import generate
        new = Path(tempfile.mkdtemp(prefix="secrets-", dir=self.secrets_dir.parent))
        generate(new, with_tls=True)
        given = {name: self.secret(name) for name in keep} | (values or {})
        for name in given:
            (new / name).write_text(given[name], encoding="utf-8")
        for name, value in derive_secrets(load_registry(), {p.name: p.read_text(encoding="utf-8") for p in new.iterdir()}, "dev").items():
            (new / name).write_text(value, encoding="utf-8")
        write_key_ids(new)
        env_file = new.with_name(f"{new.name}.env")
        env_file.write_text(self.env_file.read_text(encoding="utf-8") + format_env_file({"SOLACE_SECRETS_DIR": new.as_posix()} | (env or {})),
                            encoding="utf-8")
        return ComposeProject(self.name, env_file, files=self.files, secrets_dir=new)

    def stop(self, service: str) -> None:
        """Stop a service the regular way (SIGTERM, then its stop grace period)."""
        self._check(f"docker compose stop {service}", self._call(["stop", service], timeout=300))

    def _docker_run(self, what: str, args) -> subprocess.CompletedProcess:
        proc = subprocess.run([self._docker or "docker", *args], env=_scrubbed_env(), stdin=subprocess.DEVNULL,  # noqa: S603
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, check=False)
        return self._check(what, proc)

    def destroy_volume(self, service: str, volume: str) -> None:
        """Lose ``volume`` for good: kill ``service`` and every other container that mounts it, then remove it."""
        name = f"{self.name}_{volume}"
        ids = {*self._labelled(["ps", "-a"], f"label=com.docker.compose.service={service}"),
               *self._labelled(["ps", "-a"], f"volume={name}")}
        if ids:
            self._docker_run(f"docker rm {service}", ["rm", "-f", *sorted(ids)])
        self._docker_run(f"docker volume rm {volume}", ["volume", "rm", name])

    def textfile(self, name: str) -> str:
        """One file of the ``solace_textfile_metrics`` volume, read by a throwaway container as nobody (node-exporter)."""
        return self._docker_run(f"reading {name}", [
            "run", "--rm", "--network", "none", "--user", "65534", "--entrypoint", "cat", "-v",
            f"{self.name}_solace_textfile_metrics:/textfile:ro", POSTGRES_IMAGE, f"/textfile/{name}"]).stdout

    def _labelled(self, listing, *filters) -> list:
        """IDs from a docker listing (``["ps", "-a"]``, ``["volume", "ls"]``, ...) of this project's objects."""
        args = [self._docker or "docker", *listing, "-q", "--filter", f"label={PROJECT_LABEL}={self.name}"]
        for extra in filters:
            args += ["--filter", extra]
        proc = subprocess.run(args, env=_scrubbed_env(), stdin=subprocess.DEVNULL, capture_output=True,  # noqa: S603
                              text=True, encoding="utf-8", errors="replace", timeout=60, check=False)
        return proc.stdout.split()

    def inspect_env(self, service: str) -> str:
        """The configured environment of the service's container, as ``docker inspect`` shows it (JSON text)."""
        ids = self._labelled(["ps", "-a"], f"label=com.docker.compose.service={service}")
        proc = subprocess.run([self._docker or "docker", "inspect", "--format", "{{json .Config.Env}}", *ids],  # noqa: S603
                              env=_scrubbed_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60, check=False)
        return self._check(f"docker inspect {service}", proc).stdout

    def secret(self, source: str) -> str:
        """The value of one secret of this project: its generated file, or the dev default without a directory."""
        if self.secrets_dir is not None:
            return (self.secrets_dir / source).read_text(encoding="utf-8")
        return next(v.dev_default or "" for v in load_registry() if v.secret and v.source == source)

    def secret_values(self) -> list:
        """Every secret value of this project long enough to search for (never print them)."""
        names = {v.source for v in load_registry() if v.secret and v.source and "dev" in v.profiles and not v.retired}
        return [value for value in map(self.secret, sorted(names)) if len(value) >= 8]

    def leftovers(self) -> dict:
        """The containers, volumes and networks still labelled with this project (names only)."""
        found = {kind: self._labelled(listing) for kind, listing in
                 (("containers", ["ps", "-a"]), ("volumes", ["volume", "ls"]), ("networks", ["network", "ls"]))}
        return {kind: ids for kind, ids in found.items() if ids}

    def down(self) -> None:
        """``down -v --remove-orphans``; anything still labelled with the project is then force-removed
        and reported, so a failed teardown fails the test instead of leaking resources."""
        # "*": also the volumes that only a service behind a profile mounts (run() starts one without naming it)
        proc = self._call(["down", "-v", "--remove-orphans", "--timeout", "10"], profiles=("*",), timeout=300)
        left = self.leftovers()
        for kind, removal in (("containers", ["rm", "-f", "-v"]), ("volumes", ["volume", "rm", "-f"]),
                              ("networks", ["network", "rm"])):
            if left.get(kind):
                subprocess.run([self._docker or "docker", *removal, *left[kind]], env=_scrubbed_env(),  # noqa: S603
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False)
        if proc.returncode != 0 or left:
            raise ComposeProjectError(f"docker compose down left {sorted(left) or 'an error'} "
                                      f"(exit {proc.returncode}):\n{_tail(proc.stderr)}")

def _dev_env_file(tmp_path, **settings) -> Path:
    env_file = tmp_path / "compose.env"
    if os.environ.get("SOLACE_IMAGE_TAG"):   # a lane that builds under its own tag, as the e2e harness allows
        settings["SOLACE_IMAGE_TAG"] = os.environ["SOLACE_IMAGE_TAG"]
    write_synthetic_env(env_file, profile="dev", environment="development")
    with env_file.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(format_env_file({name: str(_free_port()) for name in HOST_PORT_SOURCES} | settings))
    return env_file

@pytest.fixture
def compose_project(tmp_path):
    """A fresh ``solace-deploytest-<8 hex>`` project on the dev profile; torn down with its volumes."""
    project = ComposeProject(f"solace-deploytest-{secrets.token_hex(4)}", _dev_env_file(tmp_path))
    try:
        yield project
    finally:
        project.down()

@pytest.fixture
def generated_project(tmp_path):
    """As ``compose_project``, on secrets from ``deploy.env.generate_dev_env`` (docker-compose.secrets.yml), with the
    Postgres TLS files that docker-compose.backup.yml needs."""
    from deploy.env.generate_dev_env import generate
    secrets_dir = tmp_path / "secrets"
    generate(secrets_dir, with_tls=True)
    gid = next(p.stat().st_gid for p in secrets_dir.iterdir() if p.name == "REDIS_PASSWORD")
    env_file = _dev_env_file(tmp_path, SOLACE_SECRETS_DIR=secrets_dir.as_posix(), SOLACE_SECRETS_GID=str(gid))
    project = ComposeProject(f"solace-deploytest-{secrets.token_hex(4)}", env_file,
                             files=[*PROFILES["dev"], DEV_SECRETS_FILE], secrets_dir=secrets_dir)
    try:
        yield project
    finally:
        project.down()

# --- caddy_adapt: the Caddyfile adapted to JSON by the pinned Caddy image (real infra, WS-03.5) -----

CADDY_IMAGE = "caddy:2.8-alpine@sha256:af32e97399febea808609119bb21544d0265c58a02836576e32a2d082c262c17"

@pytest.fixture
def caddy_adapt():
    """``caddy_adapt(env) -> dict``: ``caddy adapt`` of the repo Caddyfile with ``env`` as ``-e`` values.

    Runs ``docker run --rm`` on the pinned image with the Caddyfile mounted read-only; nothing
    else is mounted and nothing persists. Raises with caddy's stderr tail when adapting fails.
    """
    docker = shutil.which("docker") or "docker"

    def _adapt(env: dict) -> dict:
        cmd = [docker, "run", "--rm", "--network", "none",
               "-v", f"{(REPO / 'Caddyfile').as_posix()}:/etc/caddy/Caddyfile:ro"]
        for key, value in env.items():
            cmd += ["-e", f"{key}={value}"]
        cmd += [CADDY_IMAGE, "caddy", "adapt", "--config", "/etc/caddy/Caddyfile", "--adapter", "caddyfile"]
        # S603: a docker argv list (no shell) built from the test code's own arguments
        proc = subprocess.run(cmd, env=_scrubbed_env(), stdin=subprocess.DEVNULL, capture_output=True,  # noqa: S603
                              text=True, encoding="utf-8", errors="replace", timeout=300, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"caddy adapt failed (exit {proc.returncode}):\n{_tail(proc.stderr)}")
        return json.loads(proc.stdout)
    return _adapt

# --- sops_tools: the pinned sops and age in the solace/sops-tools image (real infra, WS-03.8) --------

SOPS_TOOLS_IMAGE = "solace/sops-tools:test"

@pytest.fixture(scope="session")
def _sops_tools_image():
    docker = shutil.which("docker") or "docker"
    # S603: docker argv lists (no shell) built from the test code's own arguments
    build = subprocess.run([docker, "build", "-f", "deploy/sops/Dockerfile", "-t", SOPS_TOOLS_IMAGE, "."], cwd=REPO,  # noqa: S603
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=COMPOSE_TIMEOUT_SECONDS, check=False)
    if build.returncode != 0:
        raise RuntimeError(f"building {SOPS_TOOLS_IMAGE} failed (exit {build.returncode}):\n{_tail(build.stderr)}")
    yield SOPS_TOOLS_IMAGE
    subprocess.run([docker, "rmi", SOPS_TOOLS_IMAGE], capture_output=True, timeout=120, check=False)  # noqa: S603

@pytest.fixture
def sops_tools(_sops_tools_image):
    """``sops_tools(script, *, work) -> CompletedProcess``: ``sh -c script`` in the tools image, as root and without a
    network. The repo is read-only at /src (working directory and PYTHONPATH), ``work`` is /work, and /run/secrets is a
    tmpfs, as on a strict host. Keep every key and value synthetic and under ``work``.
    """
    docker = shutil.which("docker") or "docker"

    def _run(script: str, *, work: Path) -> subprocess.CompletedProcess:
        cmd = [docker, "run", "--rm", "--network", "none", "--user", "0", "-v", f"{REPO.as_posix()}:/src:ro", "-w", "/src",
               "-e", "PYTHONPATH=/src", "-v", f"{Path(work).as_posix()}:/work", "--tmpfs", "/run/secrets:rw,mode=0700",
               _sops_tools_image, "sh", "-c", script]
        return subprocess.run(cmd, env=_scrubbed_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True,  # noqa: S603
                              encoding="utf-8", errors="replace", timeout=300, check=False)
    return _run

def strict_env_file(path: Path) -> dict:
    """Write a synthetic strict (production) env file for a ComposeProject over PROFILES["strict"], and its secrets
    directory next to it (one file per secret; no TLS files, which only database clients and postgres mount).

    Returns every value, of the settings and of the files, so a test can compare them in-process; they are written,
    never printed. The files are 0644 inside a private directory, so that every container user can read its own.
    """
    registry = load_registry()
    settings = synthetic_values(registry, profile="strict", environment="production", extra_sources=LEGACY_RENDER_SOURCES)
    files = secret_values_for_render(registry, "strict", values=settings)
    secrets_dir = Path(path).parent / "secrets"
    secrets_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, value in files.items():
        (secrets_dir / name).write_text(value, encoding="utf-8")
        (secrets_dir / name).chmod(0o644)
    write_key_ids(secrets_dir)
    settings["SOLACE_SECRETS_DIR"] = secrets_dir.as_posix()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(format_env_file({k: v for k, v in settings.items() if k not in files}))
    return settings | files
