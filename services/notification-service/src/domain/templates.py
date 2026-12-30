"""
Solace-AI Notification Service - Template Management.

Notification template definitions and rendering engine using Jinja2.
Supports multiple template types for email, SMS, and push notifications.

Architecture Layer: Domain
Principles: Template Method Pattern, Factory Pattern, Immutability
"""
from __future__ import annotations

import unicodedata
from datetime import datetime, timezone
from enum import Enum
from itertools import groupby
from typing import Any
from uuid import UUID, uuid4

from jinja2 import Environment, BaseLoader, TemplateError, StrictUndefined
from pydantic import BaseModel, Field, field_validator
import structlog

logger = structlog.get_logger(__name__)


class TemplateType(str, Enum):
    """Notification template types."""
    EMAIL_VERIFICATION = "email_verification"
    PASSWORD_RESET = "password_reset"
    WELCOME = "welcome"
    ACCOUNT_LOCKED = "account_locked"
    ACCOUNT_EXISTS = "account_exists"
    CLINICIAN_ALERT = "clinician_alert"
    CRISIS_ESCALATION = "crisis_escalation"
    APPOINTMENT_REMINDER = "appointment_reminder"
    SESSION_SUMMARY = "session_summary"
    CONSENT_REQUEST = "consent_request"
    SYSTEM_ALERT = "system_alert"
    # Safety event-driven templates
    CRISIS_ALERT = "crisis_alert"
    CRISIS_UPDATE = "crisis_update"
    RISK_ALERT = "risk_alert"


class TemplateNotFoundError(Exception):
    """Raised when a template is not found."""
    def __init__(self, template_type: TemplateType) -> None:
        self.template_type = template_type
        super().__init__(f"Template not found: {template_type.value}")


class TemplateRenderError(Exception):
    """Raised when template rendering fails."""
    def __init__(self, template_type: TemplateType, reason: str) -> None:
        self.template_type = template_type
        self.reason = reason
        super().__init__(f"Failed to render template {template_type.value}: {reason}")


class NotificationTemplate(BaseModel):
    """
    Notification template definition.

    Templates use Jinja2 syntax for variable interpolation.
    Each template has subject, body, and optional HTML body.
    """
    template_id: UUID = Field(default_factory=uuid4, description="Unique template ID")
    template_type: TemplateType = Field(..., description="Template type")
    name: str = Field(..., min_length=1, max_length=100, description="Template name")
    description: str = Field(default="", max_length=500, description="Template description")

    subject_template: str = Field(..., min_length=1, description="Subject line template (Jinja2)")
    body_template: str = Field(..., min_length=1, description="Plain text body template (Jinja2)")
    html_template: str | None = Field(default=None, description="HTML body template (Jinja2)")

    required_variables: list[str] = Field(default_factory=list, description="Required template variables")
    default_values: dict[str, Any] = Field(default_factory=dict, description="Default variable values")

    version: str = Field(default="1.0", description="Template version")
    is_active: bool = Field(default=True, description="Whether template is active")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = {"frozen": False}

    @field_validator("required_variables", mode="before")
    @classmethod
    def ensure_list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        return list(v) if isinstance(v, (list, tuple, set)) else [v]


class RenderedTemplate(BaseModel):
    """Result of template rendering."""
    template_type: TemplateType
    subject: str
    body: str
    html_body: str | None = None
    rendered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# The marks that turn the order of the text after them.
_ORDER_MARKS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
# Letters and symbols that show nothing: the Hangul fillers, the blank braille pattern and the empty note head.
_BLANK = frozenset("\u115f\u1160\u2800\u3164\uffa0\U0001d159")
# How many characters without a place of their own may follow each other. The flag of a region needs six.
_LONGEST_UNSEEN_RUN = 6


def _has_a_place(c: str) -> bool:
    """Whether a reader sees ``c`` by itself: no format character, no accent or variation selector, no filler."""
    return unicodedata.category(c) not in {"Cf", "Mn", "Me"} and c not in _BLANK


def _one_line(value: Any) -> str:
    """Collapse line breaks, control characters and order marks: a value can never start another labelled line.

    Other invisible characters stay, as in the name rule of user-service: Persian and Sinhala names and emoji are written
    with them. More of them than any script needs go, and so does a word of nothing else: a page cuts a long name, and
    they would push out the part that can be read.
    """
    shown = "".join(c if c.isprintable() or (unicodedata.category(c) == "Cf" and c not in _ORDER_MARKS) else " "
                    for c in str(value))
    words = []
    for word in shown.split():
        runs = [(seen, "".join(run)) for seen, run in groupby(word, _has_a_place)]
        if any(seen for seen, _ in runs):
            words.append("".join(run for seen, run in runs if seen or len(run) <= _LONGEST_UNSEEN_RUN))
    return " ".join(words)


class TemplateEngine:
    """
    Jinja2-based template rendering engine.

    Thread-safe rendering with strict undefined variable handling. Subjects and plain-text
    bodies are never HTML, so they are not escaped (MVP-290); HTML bodies always are.
    """
    def __init__(self) -> None:
        # StrictUndefined: strict mode - fail on undefined vars
        self._text_env = Environment(loader=BaseLoader(), autoescape=False, undefined=StrictUndefined)
        self._html_env = Environment(loader=BaseLoader(), autoescape=True, undefined=StrictUndefined)
        for env in (self._text_env, self._html_env):  # the HTML one escapes the result of a filter as well
            env.filters["one_line"] = _one_line
        logger.info("template_engine_initialized")

    def render(
        self,
        template: NotificationTemplate,
        variables: dict[str, Any],
    ) -> RenderedTemplate:
        """
        Render a template with provided variables.

        Args:
            template: The notification template to render
            variables: Variables to substitute in template

        Returns:
            RenderedTemplate with subject and body rendered

        Raises:
            TemplateRenderError: If rendering fails or required variables missing
        """
        merged_vars = {**template.default_values, **variables}
        missing = [v for v in template.required_variables if v not in merged_vars]
        if missing:
            logger.warning("template_missing_variables",
                         template_type=template.template_type.value, missing=missing)
            raise TemplateRenderError(template.template_type, f"Missing required variables: {missing}")

        try:
            subject = self._render_string(self._text_env, template.subject_template, merged_vars)
            body = self._render_string(self._text_env, template.body_template, merged_vars)
            html_body = None
            if template.html_template:
                html_body = self._render_string(self._html_env, template.html_template, merged_vars)

            logger.debug("template_rendered", template_type=template.template_type.value)
            return RenderedTemplate(
                template_type=template.template_type,
                subject=subject,
                body=body,
                html_body=html_body,
            )
        except TemplateError as e:
            logger.error("template_render_failed",
                        template_type=template.template_type.value, error=str(e))
            raise TemplateRenderError(template.template_type, str(e)) from e

    @staticmethod
    def _render_string(env: Environment, template_str: str, variables: dict[str, Any]) -> str:
        """Render a single template string."""
        jinja_template = env.from_string(template_str)
        return jinja_template.render(**variables)


# The labelled lines a crisis page and a crisis update share (IF-09). The prefixes are a contract:
# the "Categories: " line is parsed by tests and tools.
_EPISODE_LINES = (
    "Level: {{ level }}\n"
    "Categories: {{ categories | one_line }}\n"
    "Detected by: {{ sources | one_line }}\n"
    "Detected at (UTC): {{ detected_at }}\n"
    "Patient: {{ patient_line | one_line }}\n"
    "Alert id: {{ alert_id }}\n"
)
# The closing sentence follows from ack_url itself, so a page can never describe a link it does not carry.
_ACKNOWLEDGE_LINES = (
    "Acknowledge: {{ ack_url }}\n"
    "{% if sign_in_url %}Sign in: {{ sign_in_url }}\n{% endif %}"
    "\n{% if (ack_url | lower).startswith(('http://', 'https://')) %}"
    "The acknowledgement link is single-use and expires in 24 hours."
    "{% if sign_in_url %} If you can sign in, use the second link instead: it also opens the patient record to you.{% endif %}"
    "{% else %}"
    "This alert has no acknowledgement link: open the patient record and act directly."
    "{% endif %}"
)
_EPISODE_VARIABLES = ("level", "categories", "sources", "detected_at", "alert_id", "alert_ref", "patient_line")


class TemplateRegistry:
    """
    Registry of notification templates.

    Provides default templates and allows custom template registration.
    Thread-safe template storage and retrieval.
    """
    def __init__(self) -> None:
        self._templates: dict[TemplateType, NotificationTemplate] = {}
        self._engine = TemplateEngine()
        self._register_default_templates()
        logger.info("template_registry_initialized", template_count=len(self._templates))

    def _register_default_templates(self) -> None:
        """Register built-in default templates."""
        defaults = [
            NotificationTemplate(
                template_type=TemplateType.EMAIL_VERIFICATION,
                name="Email Verification",
                description="Email verification link notification",
                subject_template="Verify your Solace-AI account",
                body_template="Hi {{ display_name | one_line }},\n\nPlease verify your email by clicking: {{ verification_link }}\n\nThis link expires in {{ expiry_hours }} hours.\n\nBest,\nSolace-AI Team",
                html_template="<p>Hi {{ display_name | one_line }},</p><p>Please <a href=\"{{ verification_link }}\">verify your email</a>.</p><p>This link expires in {{ expiry_hours }} hours.</p>",
                required_variables=["display_name", "verification_link", "expiry_hours"],
            ),
            NotificationTemplate(
                template_type=TemplateType.PASSWORD_RESET,
                name="Password Reset",
                description="Password reset link notification",
                subject_template="Reset your Solace-AI password",
                body_template="Hi {{ display_name | one_line }},\n\nReset your password: {{ reset_link }}\n\nThis link expires in {{ expiry_minutes }} minutes.\n\nIf you didn't request this, ignore this email.\n\nBest,\nSolace-AI Team",
                html_template="<p>Hi {{ display_name | one_line }},</p><p><a href=\"{{ reset_link }}\">Reset your password</a>.</p><p>Expires in {{ expiry_minutes }} minutes.</p>",
                required_variables=["display_name", "reset_link", "expiry_minutes"],
            ),
            NotificationTemplate(
                template_type=TemplateType.WELCOME,
                name="Welcome",
                description="Welcome notification for new users",
                subject_template="Welcome to Solace-AI, {{ display_name | one_line }}!",
                body_template="Hi {{ display_name | one_line }},\n\nWelcome to Solace-AI! We're here to support your mental health journey.\n\nGet started: {{ getting_started_link }}\n\nBest,\nSolace-AI Team",
                html_template="<p>Hi {{ display_name | one_line }},</p><p>Welcome to Solace-AI!</p><p><a href=\"{{ getting_started_link }}\">Get started</a></p>",
                required_variables=["display_name", "getting_started_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.ACCOUNT_LOCKED,
                name="Account Locked",
                description="Account locked due to failed login attempts",
                subject_template="Your Solace-AI account has been locked",
                body_template="Hi {{ display_name | one_line }},\n\nYour account was locked after {{ attempt_count }} failed login attempts.\n\nUnlock: {{ unlock_link }}\n\nIf this wasn't you, contact support.\n\nBest,\nSolace-AI Team",
                required_variables=["display_name", "attempt_count", "unlock_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.ACCOUNT_EXISTS,
                name="Account Exists",
                description="Notice to the owner of an address that somebody tried to register again",
                subject_template="You already have a Solace-AI account",
                body_template="Hi {{ display_name | one_line }},\n\nSomeone tried to create a Solace-AI account with this email address. You already have one, and nothing has changed.\n\nLog in: {{ login_link }}\n\nIf this wasn't you, ignore this email.\n\nBest,\nSolace-AI Team",
                html_template="<p>Hi {{ display_name | one_line }},</p><p>Someone tried to create a Solace-AI account with this email address. You already have one, and nothing has changed.</p><p><a href=\"{{ login_link }}\">Log in</a>.</p><p>If this wasn't you, ignore this email.</p>",
                required_variables=["display_name", "login_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.CLINICIAN_ALERT,
                name="Clinician Alert",
                description="Alert notification for clinicians",
                subject_template="[{{ severity }}] Patient Alert: {{ patient_name | one_line }}",
                body_template="Alert for patient {{ patient_name | one_line }} (ID: {{ patient_id }})\n\nSeverity: {{ severity }}\nType: {{ alert_type }}\nDetails: {{ alert_details }}\n\nReview: {{ dashboard_link }}",
                required_variables=["severity", "patient_name", "patient_id", "alert_type", "alert_details", "dashboard_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.CRISIS_ESCALATION,
                name="Crisis Escalation",
                description="Crisis escalation notification",
                subject_template="URGENT: Crisis Escalation - {{ patient_name | one_line }}",
                body_template="URGENT CRISIS ESCALATION\n\nPatient: {{ patient_name | one_line }} (ID: {{ patient_id }})\nRisk Level: {{ risk_level }}\nAssessment: {{ assessment_summary }}\n\nImmediate action required.\n\nDashboard: {{ dashboard_link }}",
                required_variables=["patient_name", "patient_id", "risk_level", "assessment_summary", "dashboard_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.APPOINTMENT_REMINDER,
                name="Appointment Reminder",
                description="Appointment reminder notification",
                subject_template="Reminder: Your Solace-AI session on {{ appointment_date }}",
                body_template="Hi {{ display_name | one_line }},\n\nReminder: You have a session scheduled for {{ appointment_date }} at {{ appointment_time }}.\n\nJoin: {{ session_link }}\n\nBest,\nSolace-AI Team",
                required_variables=["display_name", "appointment_date", "appointment_time", "session_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.SESSION_SUMMARY,
                name="Session Summary",
                description="Post-session summary notification",
                subject_template="Your Solace-AI session summary - {{ session_date }}",
                body_template="Hi {{ display_name | one_line }},\n\nHere's your session summary from {{ session_date }}:\n\n{{ summary_content }}\n\nView full report: {{ report_link }}\n\nBest,\nSolace-AI Team",
                required_variables=["display_name", "session_date", "summary_content", "report_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.CONSENT_REQUEST,
                name="Consent Request",
                description="Request for consent notification",
                subject_template="Consent required: {{ consent_type }}",
                body_template="Hi {{ display_name | one_line }},\n\nWe need your consent for: {{ consent_type }}\n\nDetails: {{ consent_description }}\n\nReview and respond: {{ consent_link }}\n\nBest,\nSolace-AI Team",
                required_variables=["display_name", "consent_type", "consent_description", "consent_link"],
            ),
            NotificationTemplate(
                template_type=TemplateType.SYSTEM_ALERT,
                name="System Alert",
                description="System alert notification",
                subject_template="[{{ severity }}] System Alert: {{ alert_title }}",
                body_template="System Alert\n\nSeverity: {{ severity }}\nTitle: {{ alert_title }}\nDetails: {{ alert_message }}\nTime: {{ timestamp }}\n\nAction: {{ action_required }}",
                required_variables=["severity", "alert_title", "alert_message", "timestamp", "action_required"],
            ),
            # Safety event-driven templates
            NotificationTemplate(
                template_type=TemplateType.CRISIS_ALERT,
                name="Crisis Alert",
                description="Crisis page to a clinician (IF-09): category codes only, never message text",
                subject_template="[Solace CRISIS {{ level }}] action required - ref {{ alert_ref }}{{ page_note }}",
                body_template=_EPISODE_LINES + _ACKNOWLEDGE_LINES,
                required_variables=[*_EPISODE_VARIABLES, "ack_url"],
                default_values={"page_note": "", "sign_in_url": ""},
            ),
            NotificationTemplate(
                template_type=TemplateType.CRISIS_UPDATE,
                name="Crisis Update",
                description="New detection on a crisis episode that a clinician already acknowledged (IF-09)",
                subject_template="[Solace CRISIS UPDATE {{ level }}] ref {{ alert_ref }}",
                body_template=_EPISODE_LINES,
                required_variables=list(_EPISODE_VARIABLES),
            ),
            NotificationTemplate(
                template_type=TemplateType.RISK_ALERT,
                name="Risk Monitoring Summary",
                description="Elevated-risk assessments of one user in one window: category codes only",
                subject_template="[Solace RISK {{ level }}] monitoring summary - {{ assessment_count }} assessment(s)",
                body_template="Level: {{ level }}\nCategories: {{ categories | one_line }}\nAssessments: {{ assessment_count }}\nWindow start (UTC): {{ window_start }}\nWindow end (UTC): {{ window_end }}\nUser id: {{ user_id }}\n\nThis is a monitoring summary, not a crisis page.",
                required_variables=["level", "assessment_count", "window_start", "window_end", "user_id", "categories"],
            ),
        ]
        for template in defaults:
            self._templates[template.template_type] = template

    def get_template(self, template_type: TemplateType) -> NotificationTemplate:
        """Get a template by type."""
        template = self._templates.get(template_type)
        if not template:
            logger.warning("template_not_found", template_type=template_type.value)
            raise TemplateNotFoundError(template_type)
        return template

    def register_template(self, template: NotificationTemplate) -> None:
        """Register or update a template."""
        self._templates[template.template_type] = template
        logger.info("template_registered", template_type=template.template_type.value,
                   name=template.name)

    def render_template(
        self,
        template_type: TemplateType,
        variables: dict[str, Any],
    ) -> RenderedTemplate:
        """Render a template by type with variables."""
        template = self.get_template(template_type)
        return self._engine.render(template, variables)

    def list_templates(self, active_only: bool = True) -> list[NotificationTemplate]:
        """List all registered templates."""
        templates = list(self._templates.values())
        if active_only:
            templates = [t for t in templates if t.is_active]
        return templates
