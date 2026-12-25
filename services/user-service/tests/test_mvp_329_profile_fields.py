"""MVP-329 / MVP-331: profile URLs and bios are safe to render later; the dead therapy-progress client is gone."""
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


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/html;base64,PHNjcmlwdD4=",
                                 "http://tracker.example/p.gif", "https://exa mple.test/a.png",
                                 "//evil.example/x.png", "https://user:pw@cdn.example.test/a.png",
                                 " ", "/a.png", "https:///a.png", "https://:443/a.png", "https://@cdn.example.test/a.png",
                                 "https://cdn.example.test:99999/a.png", "https://cdn.example.test:port/a.png",
                                 "https://[::1/a.png", "https://cdn.example.test\\@evil.example/a.png",
                                 " https://cdn.example.test/a.png", "https://cdn.example.test/a\n.png",
                                 "https://cdn.example.test/a\x00.png", 'https://cdn.example.test/a.png"onerror="x',
                                 "https://cdn.example.test/<script>",
                                 # One refused character each, so that no other rule hides a lost one.
                                 "https://cdn.example.test\\a.png", "https://cdn.example.test/a\\b.png",
                                 "https://cdn.example.test/a<b", "https://cdn.example.test/a>b",
                                 'https://cdn.example.test/a"b', "https://cdn.example.test/a\u2028b",
                                 "https://cdn.example.test/\ud800", "https://cdn.example.test/" + "a" * 500])
def test_mvp_329_avatar_url_must_be_plain_https(url) -> None:
    with pytest.raises(ValidationError):
        UpdateProfileRequest(avatar_url=url)


@pytest.mark.parametrize("bio", ["<script>alert(1)</script>", "a > b", "a < b", "bad\x00byte", "\x1b[31mred", "lone\rreturn",
                                 "next\x85line", "half\ud800pair", "a" * 501])
def test_mvp_329_bio_rejects_markup_and_control_characters(bio) -> None:
    with pytest.raises(ValidationError):
        UpdateProfileRequest(bio=bio)


@pytest.mark.parametrize("field,value", [("avatar_url", "http://secretmarker.example/p.gif"),
                                         ("avatar_url", "https://secretmarker.example:port/"),
                                         ("avatar_url", "https://[secretmarker/"),
                                         ("bio", "<secretmarker>"), ("bio", "secretmarker\x00")])
def test_mvp_329_the_error_message_never_quotes_the_value(field, value) -> None:
    with pytest.raises(ValidationError) as caught:
        UpdateProfileRequest(**{field: value})
    errors = caught.value.errors()
    assert [error["loc"] for error in errors] == [(field,)]
    assert "secretmarker" not in errors[0]["msg"]


def test_mvp_329_plain_values_are_accepted() -> None:
    request = UpdateProfileRequest(avatar_url="https://cdn.example.test/a.png", bio="Line one\nLine two\tend")
    assert request.avatar_url == "https://cdn.example.test/a.png"
    assert request.bio == "Line one\nLine two\tend"
    assert UpdateProfileRequest(avatar_url="https://cdn.example.test:8443/a.png?v=1&s=%20#x").avatar_url
    assert UpdateProfileRequest(avatar_url=None, bio=None).model_dump(exclude_none=True) == {}


@pytest.mark.parametrize("stored", ["https://cdn.example.test/me.png", "http://old.example/me.png", ""])
async def test_mvp_329_an_empty_value_clears_the_field(stored) -> None:
    users = InMemoryUserRepository()
    user = User(email="c@example.com", password_hash="x", display_name="C", avatar_url=stored, bio="about me")
    await users.save(user)
    service = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository())
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(user_id=user.user_id)
    app.dependency_overrides[audited_user] = lambda: AuthenticatedUser(user_id=str(user.user_id), token_type=TokenType.ACCESS)
    app.dependency_overrides[get_user_service] = lambda: service

    answer = TestClient(app).put("/users/me", json={"display_name": "New", "avatar_url": "", "bio": ""})

    assert answer.status_code == 200
    assert (answer.json()["display_name"], answer.json()["avatar_url"]) == ("New", "")
    kept = await users.get_by_id(user.user_id)
    assert (kept.display_name, kept.avatar_url, kept.bio) == ("New", "", "")


def test_mvp_329_windows_line_breaks_are_stored_as_newlines() -> None:
    assert UpdateProfileRequest(bio="one\r\ntwo").bio == "one\ntwo"


def test_mvp_329_an_account_with_an_older_stored_value_stays_readable() -> None:
    user = User(email="old@example.com", password_hash="x", display_name="Old",
                avatar_url="http://old.example/a.png", bio="<b>old</b>")
    assert user.bio == "<b>old</b>" and user.avatar_url == "http://old.example/a.png"


def test_mvp_331_dead_therapy_progress_client_is_gone() -> None:
    from src.domain import service

    assert not hasattr(service.UserService, "get_progress")
    assert not hasattr(service.UserService, "_fetch_therapy_progress")
    assert not hasattr(service.UserService, "_get_service_auth_headers")
    assert not hasattr(service, "UserProgress")
    assert not hasattr(service, "ServiceTokenManager")
    assert "therapy_service_url" not in service.ServiceIntegrationSettings.model_fields
