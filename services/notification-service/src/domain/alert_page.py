"""
Solace-AI Notification Service - The page on which a clinician signs in and acknowledges an alert by its id (WS-13.F12).

``alert_page.html`` is the whole page: one file without any other, the same for everybody, so it tells nobody whether an
alert exists. It calls the sign-in of user-service and the crisis-alert routes of this service on its own origin and gives
no right of its own. The alert id stays in the fragment of the address, which a browser never sends.

Architecture Layer: Domain
"""
from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

from .ack_pages import ACK_RESPONSE_HEADERS

ALERT_PAGE = Path(__file__).with_name("alert_page.html").read_text(encoding="utf-8")


def _hash_of(tag: str) -> str:
    """The CSP source of the one ``<tag>`` in the page. A second one would not be covered, so it stops the start."""
    [inside] = re.findall(rf"<{tag}>(.*?)</{tag}>", ALERT_PAGE, re.DOTALL)
    return f"'sha256-{base64.b64encode(hashlib.sha256(inside.encode()).digest()).decode()}'"


ALERT_PAGE_HEADERS = {
    **ACK_RESPONSE_HEADERS,
    "Content-Security-Policy": "; ".join([
        "default-src 'none'", f"script-src {_hash_of('script')}", f"style-src {_hash_of('style')}", "connect-src 'self'",
        "form-action 'none'", "base-uri 'none'", "frame-ancestors 'none'",
        "require-trusted-types-for 'script'", "trusted-types 'none'",
    ]),
}
