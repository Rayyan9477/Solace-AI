"""
Solace-AI Notification Service - The pages behind the one-time acknowledgement link (MVP-082, IF-09).

Plain HTML without script, style or any request to another resource. The pages name the alert by its short reference and
level only: who the patient is and the link token never appear on them. After an acknowledgement they lead to the page of
``alert_page``, with the alert id in the fragment of the address: no server, proxy or log sees it there.

Architecture Layer: Domain
"""
from __future__ import annotations

from html import escape
from uuid import UUID

from .episodes import AckOutcome, CrisisEpisode

SIGN_IN_PATH = "/api/v1/notifications/crisis-alerts/sign-in"

# On every response of the link routes. The referrer is also switched off in the page itself, because the edge replaces
# the Referrer-Policy header and the token is part of the URL.
ACK_RESPONSE_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex",
    "Content-Security-Policy": "default-src 'none'; form-action 'self'",
}

# The link does not say who used it, so it gives no access to the record: that needs an acknowledgement by id.
_ACKNOWLEDGED = ("Alert acknowledged",
                 "The alert is acknowledged. This link does not say who you are, so it does not open the patient record. "
                 "Sign in and acknowledge the alert by its id, which is in the page you got. Then open the record.")
_ALREADY_ACKNOWLEDGED = ("Alert already acknowledged",
                         "This alert was already acknowledged. If you are not sure who has taken it over, check with your team. "
                         "If it was you, with a link, and you cannot open the patient record: "
                         "Sign in and acknowledge the alert by its id, which is in the page you got.")
_RESOLVED = ("Alert already resolved", "This alert was already resolved. There is nothing left to acknowledge.")
_REFUSED = ("Link not valid",
            "This link is unknown, has expired or was replaced by a newer page. The alert was not acknowledged. "
            "Use the link in the latest page, and follow the on-call procedure if you have none.")
_RESULTS = {
    AckOutcome.ACKNOWLEDGED: _ACKNOWLEDGED,
    AckOutcome.ALREADY_ACKNOWLEDGED: _ALREADY_ACKNOWLEDGED,
    AckOutcome.RESOLVED: _RESOLVED,
    AckOutcome.ALREADY_RESOLVED: _RESOLVED,
}


def sign_in_url(alert_id: UUID, *, base_url: str = "") -> str:
    """Where a clinician signs in and acknowledges this alert by its id."""
    return f"{base_url.rstrip('/')}{SIGN_IN_PATH}#{alert_id}"


def _page(title: str, *body: str) -> str:
    """One HTML document. ``title`` and ``body`` are markup: the caller escapes every value in them."""
    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="referrer" content="no-referrer">',
        f"<title>{title}</title>",
        "</head>",
        "<body>",
        f"<h1>{title}</h1>",
        *body,
        "</body>",
        "</html>",
        "",
    ])


def render_confirm_page(episode: CrisisEpisode, *, refused: bool = False) -> str:
    """The form that acknowledges ``episode``. It posts the level it shows, so a rise after it was shown is noticed.

    ``refused`` tells that a confirmation was just refused. The form has no ``action``: the browser posts to the address
    of the page, so the token is not written into it.
    """
    level = escape(episode.max_level)
    notice = ("<p><strong>The alert was not acknowledged: it may have changed since you opened this page. "
              "Check the level and confirm again.</strong></p>")
    return _page(
        "Acknowledge crisis alert",
        *([notice] if refused else []),
        f"<p>Alert: {escape(episode.ref)}</p>",
        f"<p>Level: {level}</p>",
        "<p>Confirm that you take this alert over. Until then it stays open.</p>",
        '<form method="post">',
        f'<input type="hidden" name="level" value="{level}">',
        '<button type="submit">Acknowledge the alert</button>',
        "</form>",
    )


def render_result_page(outcome: AckOutcome, *, alert_id: UUID | None = None) -> str:
    """What an opened or confirmed link did. Every outcome that is not a success reads as not acknowledged.

    An acknowledged alert is still to be acknowledged by its id, so with ``alert_id`` the page leads there.
    """
    title, text = _RESULTS.get(outcome, _REFUSED)
    acknowledged = outcome in (AckOutcome.ACKNOWLEDGED, AckOutcome.ALREADY_ACKNOWLEDGED)
    return _page(escape(title), f"<p>{escape(text)}</p>", *(
        [f'<p><a href="{escape(sign_in_url(alert_id))}">Sign in and acknowledge in your name</a></p>']
        if acknowledged and alert_id is not None else []))


def render_unavailable_page() -> str:
    """The alert store failed, so nothing is known about the alert."""
    return _page("Try again", "<p>The service is not available. Treat the alert as not acknowledged. Open the link again "
                              "in a minute, and follow the on-call procedure if this page comes back.</p>")
