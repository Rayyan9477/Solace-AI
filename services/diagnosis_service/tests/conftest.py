"""
Pytest configuration for Diagnosis Service tests.
"""
import sys
from pathlib import Path

import pytest

project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


@pytest.fixture(scope="session", autouse=True)
def _warm_lexicon() -> None:
    """Load the crisis lexicon before the first turn, as the service does at start-up: a turn has a time limit."""
    from solace_clinical.lexicon import load_lexicon
    load_lexicon()
