"""
Unit tests for notification templates module.
"""
import sys
from pathlib import Path

import pytest
from uuid import uuid4

from src.domain.crisis_paging import _patient_line
from src.domain.recipients import CareTeam
from src.domain.templates import (
    TemplateType,
    NotificationTemplate,
    TemplateRegistry,
    TemplateEngine,
    RenderedTemplate,
    TemplateNotFoundError,
    TemplateRenderError,
    _one_line,
)


class TestNotificationTemplate:
    """Tests for NotificationTemplate model."""

    def test_create_template_with_required_fields(self):
        """Test creating a template with required fields."""
        template = NotificationTemplate(
            template_type=TemplateType.WELCOME,
            name="Test Welcome",
            subject_template="Welcome {{ name }}",
            body_template="Hello {{ name }}, welcome!",
        )
        assert template.template_type == TemplateType.WELCOME
        assert template.name == "Test Welcome"
        assert template.is_active is True

    def test_create_template_with_all_fields(self):
        """Test creating a template with all fields."""
        template = NotificationTemplate(
            template_type=TemplateType.EMAIL_VERIFICATION,
            name="Email Verification",
            description="Verify user email",
            subject_template="Verify your email",
            body_template="Click {{ link }}",
            html_template="<a href='{{ link }}'>Verify</a>",
            required_variables=["link"],
            default_values={"expiry": "24 hours"},
            version="2.0",
            is_active=True,
        )
        assert template.required_variables == ["link"]
        assert template.default_values == {"expiry": "24 hours"}
        assert template.version == "2.0"

    def test_required_variables_default_empty(self):
        """Test that required_variables defaults to empty list."""
        template = NotificationTemplate(
            template_type=TemplateType.WELCOME,
            name="Test",
            subject_template="Subject",
            body_template="Body",
        )
        assert template.required_variables == []


class TestTemplateEngine:
    """Tests for TemplateEngine."""

    @pytest.fixture
    def engine(self):
        return TemplateEngine()

    @pytest.fixture
    def simple_template(self):
        return NotificationTemplate(
            template_type=TemplateType.WELCOME,
            name="Simple Template",
            subject_template="Hello {{ name }}",
            body_template="Welcome to {{ service }}, {{ name }}!",
            required_variables=["name", "service"],
        )

    def test_render_template_success(self, engine, simple_template):
        """Test successful template rendering."""
        result = engine.render(simple_template, {"name": "John", "service": "Solace-AI"})
        assert isinstance(result, RenderedTemplate)
        assert result.subject == "Hello John"
        assert result.body == "Welcome to Solace-AI, John!"
        assert result.html_body is None

    def test_render_template_with_html(self, engine):
        """Test rendering template with HTML body."""
        template = NotificationTemplate(
            template_type=TemplateType.EMAIL_VERIFICATION,
            name="HTML Template",
            subject_template="Verify Email",
            body_template="Click: {{ link }}",
            html_template="<a href='{{ link }}'>Click here</a>",
            required_variables=["link"],
        )
        result = engine.render(template, {"link": "https://example.com"})
        assert result.html_body == "<a href='https://example.com'>Click here</a>"

    def test_render_template_with_defaults(self, engine):
        """Test rendering with default values."""
        template = NotificationTemplate(
            template_type=TemplateType.WELCOME,
            name="Defaults Template",
            subject_template="Hello {{ name }}",
            body_template="Expiry: {{ expiry }}",
            required_variables=["name", "expiry"],
            default_values={"expiry": "24 hours"},
        )
        result = engine.render(template, {"name": "John"})
        assert result.body == "Expiry: 24 hours"

    def test_render_template_missing_required_variables(self, engine, simple_template):
        """Test rendering fails with missing required variables."""
        with pytest.raises(TemplateRenderError) as exc_info:
            engine.render(simple_template, {"name": "John"})
        assert "Missing required variables" in str(exc_info.value)
        assert "service" in str(exc_info.value)

    def test_render_template_override_defaults(self, engine):
        """Test provided values override defaults."""
        template = NotificationTemplate(
            template_type=TemplateType.WELCOME,
            name="Override Template",
            subject_template="Hello",
            body_template="Expiry: {{ expiry }}",
            required_variables=["expiry"],
            default_values={"expiry": "24 hours"},
        )
        result = engine.render(template, {"expiry": "1 hour"})
        assert result.body == "Expiry: 1 hour"


class TestTemplateRegistry:
    """Tests for TemplateRegistry."""

    @pytest.fixture
    def registry(self):
        return TemplateRegistry()

    def test_registry_has_default_templates(self, registry):
        """Test that registry initializes with default templates."""
        templates = registry.list_templates()
        assert len(templates) > 0
        template_types = [t.template_type for t in templates]
        assert TemplateType.EMAIL_VERIFICATION in template_types
        assert TemplateType.PASSWORD_RESET in template_types
        assert TemplateType.WELCOME in template_types

    def test_get_template_success(self, registry):
        """Test getting an existing template."""
        template = registry.get_template(TemplateType.EMAIL_VERIFICATION)
        assert template.template_type == TemplateType.EMAIL_VERIFICATION
        assert "display_name" in template.required_variables

    def test_get_template_not_found(self, registry):
        """Test getting a non-existent template raises error."""
        registry._templates.clear()
        with pytest.raises(TemplateNotFoundError):
            registry.get_template(TemplateType.EMAIL_VERIFICATION)

    def test_register_custom_template(self, registry):
        """Test registering a custom template."""
        custom = NotificationTemplate(
            template_type=TemplateType.SYSTEM_ALERT,
            name="Custom Alert",
            subject_template="Alert: {{ title }}",
            body_template="{{ message }}",
            required_variables=["title", "message"],
        )
        registry.register_template(custom)
        retrieved = registry.get_template(TemplateType.SYSTEM_ALERT)
        assert retrieved.name == "Custom Alert"

    def test_render_template_via_registry(self, registry):
        """Test rendering through registry."""
        result = registry.render_template(
            TemplateType.WELCOME,
            {
                "display_name": "John",
                "getting_started_link": "https://app.solace-ai.com",
            },
        )
        assert "John" in result.subject
        assert "https://app.solace-ai.com" in result.body

    def test_list_active_templates_only(self, registry):
        """Test listing only active templates."""
        inactive = NotificationTemplate(
            template_type=TemplateType.SYSTEM_ALERT,
            name="Inactive",
            subject_template="Test",
            body_template="Test",
            is_active=False,
        )
        registry.register_template(inactive)

        active_templates = registry.list_templates(active_only=True)
        all_templates = registry.list_templates(active_only=False)

        assert len(all_templates) > len(active_templates)

    def test_all_default_templates_have_required_vars(self, registry):
        """Test all default templates have documented required variables."""
        for template in registry.list_templates():
            assert isinstance(template.required_variables, list)
            for var in template.required_variables:
                assert isinstance(var, str)
                assert len(var) > 0


class TestTemplateTypes:
    """Tests for TemplateType enum."""

    def test_all_template_types_are_strings(self):
        """Test all template types have string values."""
        for template_type in TemplateType:
            assert isinstance(template_type.value, str)

    def test_template_types_are_unique(self):
        """Test all template type values are unique."""
        values = [t.value for t in TemplateType]
        assert len(values) == len(set(values))

    def test_expected_template_types_exist(self):
        """Test expected template types are defined."""
        expected = [
            "email_verification",
            "password_reset",
            "welcome",
            "clinician_alert",
            "crisis_escalation",
        ]
        actual = [t.value for t in TemplateType]
        for expected_type in expected:
            assert expected_type in actual


_VALUES = {
    "verification_link": "https://app.example.test/v", "reset_link": "https://app.example.test/r",
    "getting_started_link": "https://app.example.test/s", "unlock_link": "https://app.example.test/u",
    "login_link": "https://app.example.test/l", "session_link": "https://app.example.test/j",
    "report_link": "https://app.example.test/p", "consent_link": "https://app.example.test/c",
    "dashboard_link": "https://app.example.test/d", "expiry_hours": 24, "expiry_minutes": 30, "attempt_count": 5,
    "appointment_date": "2027-01-04", "appointment_time": "10:00", "session_date": "2027-01-04",
    "summary_content": "Synthetic", "consent_type": "research", "consent_description": "Synthetic",
    "severity": "HIGH", "patient_id": "p-1", "alert_type": "risk", "alert_details": "Synthetic", "risk_level": "HIGH",
    "assessment_summary": "Synthetic",
}


def _templates_with(variable: str) -> list[TemplateType]:
    return [t.template_type for t in TemplateRegistry().list_templates() if variable in t.required_variables]


@pytest.mark.parametrize(("variable", "kind"), [
    (variable, kind) for variable in ("display_name", "patient_name") for kind in _templates_with(variable)])
def test_ws14_f5_a_name_never_starts_a_line_of_its_own(variable: str, kind: TemplateType) -> None:
    """identity-1: a person typed the name, so it stays in the place that the template gives it."""
    registry = TemplateRegistry()

    def _lines(name: str) -> list[int]:
        mail = registry.render_template(kind, {**_VALUES, variable: name})
        return [len(mail.subject.splitlines()), len(mail.body.splitlines())]

    assert _lines("there,\n\nYour account was suspended.\r\nPS\u2028x\x85y") == _lines("Pat")
    assert "O'Brien" in registry.render_template(kind, {**_VALUES, variable: "O'Brien"}).body


@pytest.mark.parametrize("name", [
    "\u0639\u0644\u06cc\u200c\u0631\u0636\u0627",  # Persian: the zero-width non-joiner is part of the spelling
    "\u0dc1\u0dca\u200d\u0dbb\u0dd3",  # Sinhala: so is the zero-width joiner
    "Zoe \U0001f469\u200d\U0001f4bb", "\u05d3\u05d5\u05d3\u200f \u05db\u05d4\u05df", "Ann\u00adMarie", "\u845b\U000e0100\u57ce",
    "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
    "\U0001f469\u200d\u2764\ufe0f\u200d\U0001f469", "Vie\u0323\u0302t",
    "\u05d1\u05b0\u05bc\u05e8\u05b5\u05d0\u05e9\u05c1\u05b4\u0596\u05d9\u05ea", "\u115f\u1161\u11ab",
], ids=["persian", "sinhala", "emoji", "direction mark", "soft hyphen", "variation selector", "flag", "emoji with two marks",
        "two accents", "hebrew points", "hangul filler"])
@pytest.mark.parametrize(("variable", "kind"), [
    (variable, kind) for variable in ("display_name", "patient_name") for kind in _templates_with(variable)])
def test_ws14_f5_a_name_is_shown_as_it_is_written(variable: str, kind: TemplateType, name: str) -> None:
    """identity-1: what the name rule of user-service accepts is not taken apart."""
    registry = TemplateRegistry()
    mail, plain = (registry.render_template(kind, {**_VALUES, variable: text}) for text in (name, "PLAIN"))
    assert (mail.subject, mail.body, mail.html_body) == tuple(
        text and text.replace("PLAIN", name) for text in (plain.subject, plain.body, plain.html_body))


@pytest.mark.parametrize("mark", "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
def test_ws14_f5_a_mark_that_turns_the_text_after_it_is_never_shown(mark: str) -> None:
    assert _one_line(f"Ana{mark}Bo") == "Ana Bo"


@pytest.mark.parametrize("text", ["\u200c", "\u200d \u200f", "\u200b\n", "\u2800", "\u3164 \ufe0f", "\u0301"])
def test_ws14_f5_a_value_that_shows_nothing_is_empty(text: str) -> None:
    """The crisis page then says that no name is on record."""
    assert _one_line(text) == ""


@pytest.mark.parametrize("unseen", [
    "\u200b" * 80, "\u200d" * 97, "\u200b\u200c\u200d\u2060" * 20, "\u200b " * 48, "\u200b" * 6 + " \u200b" * 40,
    "\U000e0041" * 80, "\ufe0f" * 80, "\U000e0100" * 80, "\u034f" * 80, "\u0301" * 80, "\u20dd" * 80,
    "\u2800" * 80, "\u2800 " * 48, "\u3164" * 80, "\u115f\u1160" * 40, "\uffa0" * 80, "\U0001d159" * 80,
], ids=["zero-width spaces", "joiners", "a mix", "with spaces", "a short run, then with spaces", "tags",
        "variation selectors", "more variation selectors", "grapheme joiners", "accents", "rings", "blank braille",
        "blank braille with spaces", "hangul fillers", "jamo fillers", "half-width fillers", "null note heads"])
@pytest.mark.parametrize("name", ["{}Bob", "B{}ob", "Bob{}"], ids=["before", "inside", "after"])
def test_ws14_f5_what_nobody_sees_never_takes_the_place_of_the_name_on_a_crisis_page(name: str, unseen: str) -> None:
    """identity-1: the crisis page cuts a name to 80 characters, so those have to be the ones that the clinician can read."""
    team = CareTeam(user_id=uuid4(), display_name=name.format(unseen), contact_email="bob@example.com",
                    contact_phone_e164=None, crisis_contact_consent=True, clinicians=())
    page = TemplateRegistry().render_template(TemplateType.CRISIS_ALERT, {
        "level": "HIGH", "categories": "c", "sources": "s", "detected_at": "t", "alert_id": "a", "alert_ref": "r",
        "ack_url": "https://api.example.test/ack/t", "page_note": "", "patient_line": _patient_line(team)})
    [line] = [line for line in page.body.splitlines() if line.startswith("Patient: ")]
    shown, contact = line.removeprefix("Patient: ").rsplit(", ", 1)
    assert contact == "bob@example.com"
    assert "".join(c for c in shown if c not in unseen + " ") == "Bob"


def test_ws14_f5_letters_between_the_longest_runs_that_are_kept_are_still_read() -> None:
    """The first characters of a name always hold letters, however the unseen ones are spread."""
    text = _one_line("".join(f"{letter}{'\u200b' * 6}" for letter in "abcdefghijklmn"))
    assert text[:77].replace("\u200b", "") == "abcdefghijk" and _one_line(text) == text
    assert _one_line("a" + "\u200b" * 7 + "b") == "ab"
