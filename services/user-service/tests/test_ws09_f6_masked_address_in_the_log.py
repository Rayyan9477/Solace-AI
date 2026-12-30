"""WS-09.F6: the address in the log lines of registration and login never shows its whole local part, however short it is."""
import pytest
from src.api_auth import _mask_email


@pytest.mark.parametrize(("email", "masked"), [("a@test.invalid", "***@test.invalid"), ("ab@test.invalid", "a***@test.invalid"),
                                               ("abc@test.invalid", "a***c@test.invalid"), ("@test.invalid", "***@test.invalid"),
                                               ("no address", "***")])
def test_ws09_f6_the_log_never_shows_a_whole_local_part(email: str, masked: str) -> None:
    assert _mask_email(email) == masked
