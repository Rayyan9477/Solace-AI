"""WS-13.F3: POST /email takes every address that user-service lets register, as it is stored: in ASCII.

``EmailStr`` refused the reserved domain of the live test stack, so no verification mail was ever sent there, and turned
an international domain into Unicode, which the email channel refuses.
"""
from __future__ import annotations

from unittest.mock import patch

import aiosmtplib
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from solace_security.middleware import AuthenticatedService, get_current_service
from src import api
from src.domain.channels import ChannelRegistry, EmailChannel, EmailConfig, _validate_email_address
from src.domain.service import NotificationService
from src.domain.templates import TemplateRegistry
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository

VARIABLES = {"display_name": "X", "verification_link": "https://app.test/v?token=t", "expiry_hours": 24}


class _Relay:
    """Stands for the SMTP relay: keeps the ``To`` header of each message that it was given."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    def __call__(self, **_config: object) -> _Relay:
        return self

    async def __aenter__(self) -> _Relay:
        return self

    async def __aexit__(self, *_error: object) -> None:
        return None

    async def send_message(self, message) -> tuple[dict, str]:
        self.sent.append(message["To"])
        return {}, "OK"


def _post(address: object) -> tuple[int, list[str]]:
    """The status, and the addresses that reached the relay through the real email channel."""
    registry = ChannelRegistry()
    registry.register_channel(EmailChannel(EmailConfig(max_retries=1)))
    app = FastAPI()
    app.include_router(api.router)
    app.state.notification_service = NotificationService(TemplateRegistry(), registry, deliveries=InMemoryDeliveryRepository())
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="user-service", permissions=["service:write:notification"])
    relay = _Relay()
    with patch.object(aiosmtplib, "SMTP", relay):
        answer = TestClient(app).post("/api/v1/notifications/email", json={
            "to_email": address, "template_type": "email_verification", "variables": VARIABLES})
    return answer.status_code, relay.sent


@pytest.mark.parametrize("address", [
    "user-x@example.com",
    "user-x@test.invalid",         # the live test stack (USER_EMAIL_ALLOW_SPECIAL_USE_TLDS)
    "user.x+tag@mail.example.com",
    "user-x@xn--bcher-kva.de",     # an international domain as user-service stores it
    "user-x@example.xn--p1ai",
    "u" * 64 + "@example.com",
    "user-x@" + ".".join(letter * 60 for letter in "abcd") + ".com",  # 254 characters
])
def test_ws13_f3_a_registered_address_gets_its_mail(address) -> None:
    assert _post(address) == (202, [address])


@pytest.mark.parametrize("address", [
    "", "user-x", "user-x@", "@example.com", "user-x@localhost", "user-x@example", "user-x@-example.com", "user-x@example-.com",
    "user-x@example..com", "user-x@.example.com", "user-x@example.com.",
    "user x@example.com", "user-x@exa mple.com", "user-x@example.c", "user-x@example.1a", "user-x@[127.0.0.1]",
    "X <user-x@example.com>", "user-x@example.com,user-y@example.com", "user-x@example.com\nBcc: user-y@example.com",
    "user-x@example.com\r\n", '"user x"@example.com', "\u00fcser@example.com", "u" * 65 + "@example.com",
    "user-x1@" + ".".join(letter * 60 for letter in "abcd") + ".com", "user-x@b\u00fccher.example.com", None, 7, ["user-x@example.com"],
])
def test_ws13_f3_an_address_that_cannot_be_sent_is_a_422_and_reaches_no_channel(address) -> None:
    assert _post(address) == (422, [])


@pytest.mark.parametrize("address, valid", [
    ("user-x@example.xn--p1ai", True), ("user-x@example.museum", True), ("user-x@example.c", False), ("user-x@example.c0m", False),
    ("user-x@example.a-", False), ("user-x@a.b.example.co", True), ("user-x@example.com\n", False), ("user-x@example.xn--p1ai\n", False),
    # as before: a page goes to the relay also for an address that the operator tool accepts and the RFCs do not
    ("u" * 65 + "@example.com", True), ("user-x@ward-.example.com", True),
])
def test_ws13_f3_the_channel_accepts_an_international_top_level_domain_in_ascii(address, valid) -> None:
    assert _validate_email_address(address) is valid
