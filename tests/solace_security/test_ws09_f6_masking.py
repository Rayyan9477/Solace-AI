"""WS-09.F6 (AUD-WS-09-4): a masked email address never shows a whole local part, however short."""
from __future__ import annotations

from urllib.parse import quote

import pytest

from solace_security.phi_protection import PHIMasker, PHIType, mask_phi, phi_sanitizer_processor

ADDRESS = "j@example.com"  # synthetic
MASKED = "*@example.com"


@pytest.mark.parametrize("text,expected", [
    (ADDRESS, MASKED),
    (f"write to {ADDRESS} today", f"write to {MASKED} today"),
    (f"a\\n{ADDRESS}", f"a\\n{MASKED}"),
    (f"a\\u0020{ADDRESS}", f"a\\u0020{MASKED}"),
    ("j\\u0040example.com", "*\\u0040example.com"),
    ("email=" + quote(ADDRESS), "email=*%40example.com"),
    ("next=%2Fusers%3Femail%3D" + ADDRESS, "next=%2Fusers%3Femail%3D" + MASKED),
], ids=["plain", "in-text", "after-newline-escape", "after-unicode-escape", "escaped-at-sign", "url-encoded",
        "after-percent-escape"])
def test_ws09_f6_a_one_letter_local_part_is_masked(text, expected):
    assert mask_phi(text) == expected


@pytest.mark.parametrize("key", ["value", "path", "error_code", "detail", "email", "contact_email", "event"])
def test_ws09_f6_the_log_processor_shows_no_one_letter_address(key):
    line = phi_sanitizer_processor(None, "info", {"event": "synthetic", key: ADDRESS})
    assert ADDRESS not in str(line)


@pytest.mark.parametrize("local", ["j", "jo", "joe", "synthetic.person"])
def test_ws09_f6_the_mask_never_shows_the_whole_local_part(local):
    shown = PHIMasker().mask(f"{local}@example.com", PHIType.EMAIL).rsplit("@", 1)[0]
    assert local not in shown and len(shown) == len(local) and "*" in shown
