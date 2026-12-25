"""D-29: the profile locale is canonical BCP-47-subset text, defaults to en-US and is what the `loc` claim carries."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import InMemoryUserPreferencesRepository, InMemoryUserRepository
from pydantic import ValidationError

from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser
from solace_security.middleware import get_current_user as audited_user
from src.api import UpdateProfileRequest, get_current_user, get_user_service, router
from src.domain.entities import User
from src.domain.service import UserService


@pytest.mark.parametrize("raw,stored", [("en_us", "en-US"), ("EN-us", "en-US"), ("fr-FR", "fr-FR"),
                                        ("pt-br", "pt-BR"), ("DE", "de")])
def test_d29_profile_locale_is_canonicalized_at_the_route_model(raw, stored) -> None:
    assert UpdateProfileRequest(locale=raw).locale == stored


@pytest.mark.parametrize("raw", ["english", "en-USA", "e1-US", "en--US", "<b>en</b>", "", " en-US", "en-US\n"])
def test_d29_malformed_profile_locale_is_a_422_not_a_stored_value(raw) -> None:
    with pytest.raises(ValidationError):
        UpdateProfileRequest(locale=raw)


def test_d29_the_error_message_never_quotes_the_value() -> None:
    with pytest.raises(ValidationError) as caught:
        UpdateProfileRequest(locale="secretmarker")
    errors = caught.value.errors()
    assert [error["loc"] for error in errors] == [("locale",)]
    assert "secretmarker" not in errors[0]["msg"]


def test_d29_omitted_locale_leaves_the_profile_alone_and_new_users_default_to_en_us() -> None:
    assert UpdateProfileRequest().locale is None
    assert UpdateProfileRequest(locale=None).locale is None
    assert User(email="a@example.com", password_hash="x", display_name="A").locale == "en-US"


async def test_d29_profile_update_persists_the_canonical_locale() -> None:
    users = InMemoryUserRepository()
    user = User(email="b@example.com", password_hash="x", display_name="B")
    await users.save(user)
    service = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository())
    result = await service.update_user(user.user_id, locale="fr_fr")
    assert result.success is True and (await users.get_by_id(user.user_id)).locale == "fr-FR"


def test_d29_the_profile_route_answers_422_and_hands_the_service_only_canonical_text() -> None:
    received: list[dict] = []

    class _Service:
        async def update_user(self, user_id, **updates):
            received.append(updates)
            return SimpleNamespace(success=False, error="User not found", error_code="USER_NOT_FOUND")

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(user_id="synthetic")
    app.dependency_overrides[audited_user] = lambda: AuthenticatedUser(user_id="synthetic", token_type=TokenType.ACCESS)
    app.dependency_overrides[get_user_service] = lambda: _Service()
    client = TestClient(app)
    assert client.put("/users/me", json={"locale": "english"}).status_code == 422
    assert received == []
    client.put("/users/me", json={"locale": "en_gb"})
    assert received == [{"locale": "en-GB"}]
