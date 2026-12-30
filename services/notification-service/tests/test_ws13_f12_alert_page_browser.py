"""WS-13.F12: the page of the clinicians in a real browser, against the real app of notification-service.

Skipped where Node, Playwright or its Chromium is missing: Playwright for Python is not in the locks. The scenarios are in
``alert_page_browser.js``; the way through the edge is in tests/realinfra/notification-alert-delivery/test_ws13_f12_page_through_the_edge.py.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from alert_page_stage import SCENARIOS, Stage, browser_missing, play, serving

NAMES = re.findall(r"^scenario\(\"([^\"]+)\"", SCENARIOS.read_text(encoding="utf-8"), re.MULTILINE)
_MISSING = browser_missing()


def test_the_scenarios_are_found() -> None:
    assert len(NAMES) >= 15 and len(set(NAMES)) == len(NAMES)


@pytest.mark.skipif(_MISSING is not None, reason=_MISSING or "")
@pytest.mark.parametrize("name", NAMES)
async def test_in_the_browser(monkeypatch, name) -> None:
    async with serving(Stage(monkeypatch).app) as port:
        await play(name, site=f"http://localhost:{port}", stage=f"http://localhost:{port}")
