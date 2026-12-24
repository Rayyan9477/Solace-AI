"""MVP-212: the CI realinfra tier runs ``tests/realinfra`` in one pytest process, so its directories must load together."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci.run_suites import build_command, child_env, tier_paths  # noqa: E402


def test_mvp_212_every_realinfra_path_collects_every_directory_in_the_process_ci_gives_it() -> None:
    """One directory that keeps another service's ``src`` in the process stops the whole tier at collection."""
    env = child_env("realinfra", profile=None, require_realinfra=False)
    output = ""
    for path in tier_paths("realinfra"):
        done = subprocess.run([*build_command(path, "realinfra"), "--collect-only"], cwd=ROOT, env=env,  # noqa: S603
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        output += done.stdout
    directories = {file.parent.name for file in (ROOT / "tests" / "realinfra").glob("*/test_*.py")}
    assert "identity-auth-mfa" in directories
    assert {name for name in directories if f"tests/realinfra/{name}/" not in output} == set()
