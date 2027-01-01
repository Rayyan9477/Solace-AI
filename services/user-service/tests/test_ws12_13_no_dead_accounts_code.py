"""WS-12.13: the account code that nothing ran is gone, and the service starts without its keys.

The old sign-in path has its own guard in ``test_ws08_f6_way_back.py``.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from runtime_fakes import fake_runtime

from src import infrastructure, main
from src.domain.service import UserService

SERVICE = Path(__file__).resolve().parents[1]
DEAD_KEYS = ("FERNET_TOKEN_KEY", "FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY")
DEAD_NAMES = r"\b(TokenService|EncryptionService|create_token_service|create_encryption_service|token_service|encryption_service)\b"


@pytest.mark.parametrize("name", ["token_service.py", "encryption_service.py"])
def test_ws12_13_the_two_unused_ciphers_are_gone(name) -> None:
    assert not (SERVICE / "src" / "infrastructure" / name).exists()


def test_ws12_13_the_infrastructure_package_offers_only_what_exists() -> None:
    assert [name for name in infrastructure.__all__ if not hasattr(infrastructure, name)] == []
    assert [name for name in infrastructure.__all__ if re.search(r"Encrypt|Decrypt|Verification(?!Result)|token_service", name)] == []


def test_ws12_13_no_code_or_readme_of_the_service_names_them_or_their_keys() -> None:
    dead = re.compile("|".join((DEAD_NAMES, *DEAD_KEYS)))
    files = [SERVICE / "README.md", *sorted((SERVICE / "src").rglob("*.py"))]
    assert [path.name for path in files if dead.search(path.read_text(encoding="utf-8"))] == []


def test_ws12_13_the_pager_list_is_the_only_list_of_the_clinicians_on_call() -> None:
    """The deleted one turned a failed read into an empty list."""
    assert not hasattr(UserService, "get_on_call_clinicians")
    assert hasattr(UserService, "get_on_call_roster")


async def test_ws12_13_the_service_starts_without_the_keys(monkeypatch) -> None:
    for name in DEAD_KEYS:
        monkeypatch.delenv(name, raising=False)
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    assert state.initialized and not hasattr(state, "token_service")
