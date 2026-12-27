"""A container of ``docker compose run`` never outlives its command or its stack (MVP-039, WS-05.17). Real Docker.

Docker leaves such a container running when only its client is killed, and ``down`` ignores it, keeps the volumes and the
network that it uses, and still exits 0.
"""
from __future__ import annotations

import subprocess
from uuid import uuid4

import pytest

from solace_testing import e2e, realinfra

pytestmark = pytest.mark.realinfra

SERVICE = f"""
    image: {realinfra.MAILPIT_FALLBACK_IMAGE}
    entrypoint: [sh, -c]
    stop_grace_period: 0s
    volumes: ["data:/data"]
"""
PROBE = f"""
services:
  db:{SERVICE}
    command: ["sleep 600"]
  once:{SERVICE}
    profiles: [ops]
volumes:
  data:
"""
STAYS = "touch /data/started; sleep 600"


def _docker(*args: str) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120, check=True).stdout  # noqa: S603, S607


def _left(project: str) -> dict[str, list[str]]:
    label = f"label=com.docker.compose.project={project}"
    return {what: _docker(*listing, "-q", "--filter", label).split() for what, listing in
            {"container": ("ps", "-a"), "volume": ("volume", "ls"), "network": ("network", "ls")}.items()}


@pytest.fixture
def stack(tmp_path):
    """A small running project of the harness: ``db`` holds the volume, ``once`` runs on demand."""
    realinfra.require_docker()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name, text in {e2e.RUN_MARKER: "solace-e2e run dir\n", e2e.ENV_FILE_NAME: "", "probe.yml": PROBE}.items():
        (run_dir / name).write_text(text, encoding="utf-8")
    config = e2e.StackConfig("dev", "development", lane=f"zz{uuid4().hex[:8]}", run_dir=run_dir,
                             compose_files=[str(run_dir / "probe.yml")])
    try:
        e2e._compose(config, ["up", "-d"], timeout=300)
        yield e2e.Stack(urls={}, edge_url="", edge_auth_url="", project=config.project, mailpit_api="", fake_llm_control="",
                        pg_superuser_dsn=None, config=config, mail=None, llm=None)  # type: ignore[arg-type]
    finally:
        left = _left(config.project)
        for what, remove in {"container": ("rm", "-f", "-v"), "volume": ("volume", "rm"), "network": ("network", "rm")}.items():
            if left[what]:
                _docker(*remove, *left[what])


def test_a_command_that_ran_out_of_time_leaves_no_container(stack):
    before = _left(stack.project)
    with pytest.raises(e2e.ComposeError, match="docker compose run --rm -T did not finish within 15s"):
        stack.compose("run", "--rm", "-T", "once", STAYS, timeout=15)
    stack.compose("exec", "-T", "db", "test", "-e", "/data/started")        # it did run
    assert _left(stack.project) == before
    e2e._teardown(stack.config, strict=True)
    assert _left(stack.project) == {"container": [], "volume": [], "network": []}


def test_a_command_that_ended_gives_its_output_and_its_exit_code(stack):
    assert stack.compose("run", "--rm", "-T", "once", "echo done").stdout == "done\n"
    assert stack.compose("run", "--rm", "-T", "once", "exit 3", check=False).returncode == 3
    assert len(_left(stack.project)["container"]) == 1


def test_the_cleanup_removes_a_container_whose_client_is_gone(stack):
    """As after a killed test process: nothing could tidy up behind it."""
    _docker("compose", "-p", stack.project, "-f", stack.config.compose_files[0], "run", "-d", "once", STAYS)
    assert len(_left(stack.project)["container"]) == 2
    e2e._teardown(stack.config, strict=True)
    assert _left(stack.project) == {"container": [], "volume": [], "network": []} and not stack.config.run_dir.exists()


def test_a_cleanup_that_leaves_something_behind_says_so(stack):
    """Otherwise the next run of the lane starts on the old volume with new passwords."""
    foreign, volume = f"{stack.project}-foreign", f"{stack.project}_data"
    _docker("run", "-d", "--name", foreign, "--network", "none", "-v", f"{volume}:/data", "--entrypoint", "sleep",
            realinfra.MAILPIT_FALLBACK_IMAGE, "600")
    try:
        with pytest.raises(e2e.ComposeError, match=f"volume {volume}") as refused:
            e2e._teardown(stack.config, strict=True)
        assert "container" not in str(refused.value) and (stack.config.run_dir / e2e.RUN_MARKER).is_file()
    finally:
        _docker("rm", "-f", foreign)
    e2e._teardown(stack.config, strict=True)
    assert _left(stack.project)["volume"] == [] and not stack.config.run_dir.exists()
