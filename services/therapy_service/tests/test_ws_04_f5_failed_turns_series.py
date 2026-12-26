"""WS-04.F5: the alert on failed turns at risk needs their series at 0 from the start of the process.

``increase()`` does not see a series that first appears with the value 1.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from services.therapy_service.src.schemas import RiskLevel

REPO = Path(__file__).resolve().parents[3]
# In a process of its own: other tests of this one count failed turns. It loads what the service serves and renders what
# GET /metrics renders, the default registry.
SCRIPT = """
import services.therapy_service.src.main
from prometheus_client import generate_latest
print(generate_latest().decode())
"""


def test_ws04_f5_every_level_has_its_series_at_zero_when_the_process_starts() -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(REPO), str(REPO / "src"))), "ENVIRONMENT": "test",
           "TELEMETRY_ENABLED": "false"}
    out = subprocess.run([sys.executable, "-c", SCRIPT], cwd=REPO, env=env, capture_output=True, text=True,  # noqa: S603
                         timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    exported = {line for line in out.stdout.splitlines() if line.startswith("solace_therapy_failed_turns_total{")}
    assert exported == {f'solace_therapy_failed_turns_total{{level="{level.value}"}} 0.0' for level in RiskLevel}
