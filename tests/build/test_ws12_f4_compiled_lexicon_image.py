"""WS-12.F4: every image whose service screens messages carries the compiled crisis lexicon, made in its own build."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import build_images, dockerfiles, run_suites
from scripts.ci.images import IMAGES
from solace_clinical.lexicon import COMPILE_LEXICON, LEXICON_PATH, compiled_lexicon_path

ROOT = Path(__file__).resolve().parents[2]
_FILE = compiled_lexicon_path(LEXICON_PATH).relative_to(ROOT).as_posix()
_CODE = re.fullmatch(r'PYTHONPATH=src \.venv/bin/python -c "(.+)"', COMPILE_LEXICON)[1]
_STEP = f'RUN PYTHONPATH=/build/src /opt/venv/bin/python -c "{_CODE}"'
_SCREENS = re.compile(r"\b(?:screen_text|load_lexicon)\b")


def _screens(image) -> bool:
    source = (ROOT / image.dockerfile).parent / "src"
    return bool(image.module) and any(_SCREENS.search(path.read_text(encoding="utf-8")) for path in source.rglob("*.py"))


SCREENING = [image for image in IMAGES if _screens(image)]
OTHERS = [image for image in IMAGES if not _screens(image)]


def _text(image) -> str:
    return (ROOT / image.dockerfile).read_text(encoding="utf-8")


def test_the_screening_services_are_found() -> None:
    assert {image.name for image in SCREENING} == {
        "orchestrator-service", "safety-service", "therapy-service", "diagnosis-service", "memory-service"}
    assert [image for image in IMAGES if image.screens] == SCREENING


@pytest.mark.parametrize("image", SCREENING, ids=lambda i: i.name)
def test_the_build_stage_compiles_the_lexicon_and_the_image_takes_the_file(image) -> None:
    """A failing step fails the build: ``RUN`` with nothing after the command (``||`` is refused by test_mvp_248)."""
    builder, runtime = re.split(r"^FROM .* AS runtime$", _text(image), flags=re.MULTILINE)
    lines = builder.splitlines()
    assert lines.count(_STEP) == 1
    before = lines[:lines.index(_STEP)]
    assert "COPY src/solace_common/ ./src/solace_common/" in before and "COPY src/solace_clinical/ ./src/solace_clinical/" in before
    assert any("uv pip sync" in line for line in before)
    copies = [copy for copy in dockerfiles.parse(ROOT / image.dockerfile).copies if copy.stage == 1]
    (own,) = (copy for copy in copies if copy.sources == (f"/build/{_FILE}",))
    assert own.flags == {"from": "builder"} and own.dest == f"./{_FILE}" and own.workdir == "/app"
    whole = next(copy for copy in copies if copy.sources == ("src/",))
    assert copies.index(whole) < copies.index(own)
    assert runtime.index(_FILE) < runtime.index("USER appuser")  # root owns it: the service can read it and not write it


def test_the_step_is_the_same_in_every_image_so_that_it_runs_once_for_all_of_them() -> None:
    """BuildKit reuses a step when it and everything before it in its stage are the same."""
    stages = {_text(image).split("AS builder")[1].split("\nFROM ")[0] for image in SCREENING}
    assert len(stages) == 1


@pytest.mark.parametrize("image", OTHERS, ids=lambda i: i.name)
def test_an_image_that_does_not_screen_has_no_such_step(image) -> None:
    assert "lexicon" not in _text(image)


@pytest.mark.parametrize("current", [True, False])
def test_the_probe_of_a_built_image_fails_when_a_start_would_not_take_the_file(monkeypatch, current) -> None:
    """The file is made in one stage and used in another: only the built image can say that the two agree."""
    ran: list[list[str]] = []

    def noted(cmd, **_):
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0 if current or "compiled_lexicon_is_current" not in cmd[-1] else 1)

    monkeypatch.setattr(build_images.subprocess, "run", noted)
    for image in IMAGES:
        ran.clear()
        asked = image in SCREENING
        assert build_images.main(["--image", image.name, "--tag", "t", "--probe"]) == (1 if asked and not current else 0)
        assert [cmd for cmd in ran if "compiled_lexicon_is_current" in cmd[-1]] == ([ran[-1]] if asked else [])


def test_what_the_probe_runs_tells_a_current_file_from_none(monkeypatch, tmp_path) -> None:
    code = build_images.LEXICON_PROBE
    for current, answer in ((True, 0), (False, 1)):
        body = f"from solace_clinical import lexicon as x; x.compiled_lexicon_is_current = lambda: {current}; " + code
        assert subprocess.run([sys.executable, "-c", body], cwd=ROOT, env=run_suites.child_env(
            "unit", profile=None, require_realinfra=False), capture_output=True, timeout=120).returncode == answer


# --- the unit tier: one compile for all its test processes --------------------------------------------------------------

def _run(monkeypatch, *argv: str) -> list[list[str]]:
    ran: list[list[str]] = []

    def noted(cmd, **_):
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if "pytest" not in cmd else 0)

    monkeypatch.setattr(run_suites.subprocess, "run", noted)
    assert run_suites.main(list(argv)) == 0  # a compile that fails costs time and no test
    return ran


def test_the_unit_tier_compiles_the_lexicon_once_before_its_suites(monkeypatch) -> None:
    ran = _run(monkeypatch, "--tier", "unit")
    assert ran[0][0] == sys.executable and "write_compiled_lexicon" in ran[0][2] and "compiled_lexicon_is_current" in ran[0][2]
    assert all("pytest" in cmd for cmd in ran[1:]) and len(ran) > 5


@pytest.mark.parametrize("argv", [("--tier", "unit", "--suite", "tests/build"), ("--tier", "unit", "--path", "tests/build", "--path", "tests/deploy"), ("--tier", "unit", "--dry-run"), ("--tier", "clinical")])
def test_a_run_of_chosen_suites_does_not_pay_for_it(monkeypatch, argv) -> None:
    assert all("pytest" in cmd for cmd in _run(monkeypatch, *argv))
