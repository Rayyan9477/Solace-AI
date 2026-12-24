"""Supports MVP-029 / MVP-089 (R-13-3): a salt-only crisis pseudonym equal to the codec's search hash."""

from __future__ import annotations

import traceback
import uuid

import pytest

from solace_security.phi_codec import (
    PHIConfigError,
    PHIDecryptError,
    crisis_pseudonym,
    get_phi_codec,
    reset_phi_codec,
)

USER = uuid.UUID("abcdef01-2222-4333-8444-5555555555ab")  # letters, so that upper case differs
SALT = "search-salt-for-tests-0123456789"
OTHER_SALT = "another-salt-for-tests-987654321"
MASTER_KEY = "ab" * 32
# printf 'crisis_pseudonym\x1f<USER>' | openssl dgst -sha256 -hmac <SALT>, the first 32 hex characters
PSEUDONYM = uuid.UUID("786eafe0-8e7e-b405-ce34-e5aba3d67756")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env file is read
    for name in (
        "ENCRYPTION_MASTER_KEY",
        "ENCRYPTION_SEARCH_HASH_SALT",
        "ENCRYPTION_KEY_ID",
        "ENCRYPTION_RETIRED_KEYS_JSON",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    reset_phi_codec()
    yield
    reset_phi_codec()


def _codec_pseudonym(user_id: uuid.UUID) -> uuid.UUID:
    """The form WS-12.12 uses in safety-service, which holds the master key."""
    digest = get_phi_codec().search_hash(str(user_id), purpose="crisis_pseudonym")
    return uuid.UUID(hex=digest[:32])


def _rendered(exc: BaseException) -> str:
    """Everything a logger could print: the traceback text plus each linked exception's attributes."""
    parts = ["".join(traceback.format_exception(exc))]
    current: BaseException | None = exc
    while current is not None:
        parts.append(
            repr(current.args) + repr(vars(current)) + repr(getattr(current, "object", ""))
        )
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


def test_mvp_029_pseudonym_is_pinned(monkeypatch):
    """Stored crisis rows carry this value: another formula would unlink them from each other."""
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    assert crisis_pseudonym(USER) == PSEUDONYM


@pytest.mark.parametrize(
    "salt",
    [SALT, "s" * 16, SALT + " ", " " + SALT, "\u00e9" * 8],
    ids=["normal", "16-bytes", "trailing-space", "leading-space", "16-bytes-non-ascii"],
)
def test_mvp_029_pseudonym_equals_the_codec_search_hash(monkeypatch, salt):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", MASTER_KEY)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", salt)
    assert crisis_pseudonym(USER) == _codec_pseudonym(USER)


@pytest.mark.parametrize("salt", [None, "", "short-salt"])
def test_mvp_029_lax_accepts_any_salt_and_equals_the_codec(monkeypatch, salt):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", MASTER_KEY)
    if salt is not None:
        monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", salt)
    assert crisis_pseudonym(USER) == _codec_pseudonym(USER)


def test_mvp_029_salt_from_the_env_file_equals_the_codec(tmp_path):
    (tmp_path / ".env").write_text(
        f"ENCRYPTION_MASTER_KEY={MASTER_KEY}\nENCRYPTION_SEARCH_HASH_SALT={SALT}\n"
    )
    assert crisis_pseudonym(USER) == _codec_pseudonym(USER) == PSEUDONYM


@pytest.mark.parametrize(
    "form", [str(USER), str(USER).upper(), USER.hex, f"{{{USER}}}", USER.urn], ids=str
)
def test_mvp_029_every_form_of_one_id_gives_one_pseudonym(monkeypatch, form):
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    assert crisis_pseudonym(form) == PSEUDONYM


def test_mvp_029_pseudonym_needs_only_the_salt(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    first = crisis_pseudonym(USER)
    assert isinstance(first, uuid.UUID)
    assert first == crisis_pseudonym(USER)
    assert first != USER
    assert first != crisis_pseudonym(uuid.UUID("99999999-2222-4333-8444-555555555555"))


@pytest.mark.parametrize("environment", ["production", "staging"])
@pytest.mark.parametrize("salt", [None, "", "short-salt", "s" * 15, " " * 32, "s" * 15 + " "])
def test_mvp_029_strict_requires_a_16_byte_salt(monkeypatch, environment, salt):
    monkeypatch.setenv("ENVIRONMENT", environment)
    if salt is not None:
        monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", salt)
    with pytest.raises(PHIConfigError, match="ENCRYPTION_SEARCH_HASH_SALT") as exc:
        crisis_pseudonym(USER)
    rendered = _rendered(exc.value)
    assert str(USER) not in str(exc.value)
    if salt and salt.strip():
        assert salt not in rendered


def test_mvp_029_a_service_can_ask_for_strict(monkeypatch):
    """Notification may be strict through its own variable while the bare ENVIRONMENT is not."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "short-salt")
    with pytest.raises(PHIConfigError):
        crisis_pseudonym(USER, strict=True)


def test_mvp_029_strict_false_does_not_relax_a_strict_environment(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "short-salt")
    with pytest.raises(PHIConfigError):
        crisis_pseudonym(USER, strict=False)


def test_mvp_029_a_salt_cached_by_a_lax_call_is_checked_by_a_strict_one(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "short-salt")
    crisis_pseudonym(USER)
    with pytest.raises(PHIConfigError):
        crisis_pseudonym(USER, strict=True)
    with pytest.raises(PHIConfigError):  # the requirement stays, as in get_phi_codec
        crisis_pseudonym(USER)


def test_mvp_029_a_salt_cached_by_a_lax_call_is_checked_when_the_environment_turns_strict(
    monkeypatch,
):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "short-salt")
    crisis_pseudonym(USER)
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(PHIConfigError):
        crisis_pseudonym(USER)


def test_mvp_029_strictness_is_shared_with_the_codec(monkeypatch):
    """One process has one strictness, whichever function asked for it first."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", MASTER_KEY)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    lax = get_phi_codec()
    assert lax.decrypt("plain text", field="f", owner_id=USER) == "plain text"
    crisis_pseudonym(USER, strict=True)
    with pytest.raises(PHIDecryptError):
        get_phi_codec().decrypt("plain text", field="f", owner_id=USER)

    reset_phi_codec()
    get_phi_codec(strict=True)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "short-salt")
    with pytest.raises(PHIConfigError):
        crisis_pseudonym(USER)


def test_mvp_029_a_failure_is_not_cached(monkeypatch):
    with pytest.raises(PHIConfigError):
        crisis_pseudonym(USER)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    assert crisis_pseudonym(USER) == PSEUDONYM


def test_mvp_029_the_salt_is_cached_until_reset(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    crisis_pseudonym(USER)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", OTHER_SALT)
    assert crisis_pseudonym(USER) == PSEUDONYM
    reset_phi_codec()
    assert crisis_pseudonym(USER) != PSEUDONYM


@pytest.mark.parametrize(
    "value",
    ["not-a-uuid", "", "alice-at-example-test-0123456789", "z" * 32, "\udcff" * 32, None, 7],
    ids=ascii,
)
def test_mvp_029_non_uuid_input_is_rejected_without_the_value(monkeypatch, value):
    """``UUID`` quotes a 32-character value in its own error, so that error must not be chained."""
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    with pytest.raises(ValueError, match="^user_id must be a UUID$") as exc:
        crisis_pseudonym(value)
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None


@pytest.mark.parametrize("environment", ["test", "production"])
def test_mvp_029_undecodable_salt_never_reaches_the_error(monkeypatch, environment):
    monkeypatch.setenv("ENVIRONMENT", environment)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT + "\udcff")
    with pytest.raises(PHIConfigError, match="ENCRYPTION_SEARCH_HASH_SALT") as exc:
        crisis_pseudonym(USER)
    assert SALT not in _rendered(exc.value)


def test_mvp_029_undecodable_env_file_never_reaches_the_error(tmp_path):
    """UnicodeDecodeError keeps the whole file, the salt included, in ``.object``."""
    (tmp_path / ".env").write_bytes(b"ENCRYPTION_SEARCH_HASH_SALT=" + SALT.encode() + b"\n\xff\n")
    with pytest.raises(PHIConfigError, match="UnicodeDecodeError$") as exc:
        crisis_pseudonym(USER)
    assert SALT not in _rendered(exc.value)
