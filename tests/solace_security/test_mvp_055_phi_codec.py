"""MVP-055 / MVP-187: the IF-13 PHI codec encrypts with owner-bound AAD and one key derivation per key id."""

from __future__ import annotations

import base64
import hashlib
import hmac
import threading
import time
import traceback
import uuid

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import SecretStr

import solace_security.encryption as encryption
from solace_security.encryption import EncryptionSettings
from solace_security.phi_codec import (
    PHICodec,
    PHIConfigError,
    PHIDecryptError,
    decrypt_fields,
    encrypt_fields,
    get_phi_codec,
    reset_phi_codec,
)

KEY = bytes(range(32))
SALT = b"s" * 32
OWNER = uuid.UUID("11111111-2222-4333-8444-555555555555")
HEX_KEY = "ab" * 32
RAW_KEY = "raw-key-for-tests-of-32-bytes!!!"
SEARCH_SALT = "search-salt-for-tests-0123456789"
ENCRYPTION_VARS = (
    "ENCRYPTION_MASTER_KEY",
    "ENCRYPTION_SEARCH_HASH_SALT",
    "ENCRYPTION_KEY_ID",
    "ENCRYPTION_RETIRED_KEYS_JSON",
)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch, tmp_path):
    """No .env file, no ambient ENCRYPTION_* value and no codec left over from another test."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENVIRONMENT", "test")
    for name in ENCRYPTION_VARS:
        monkeypatch.delenv(name, raising=False)
    reset_phi_codec()
    yield
    reset_phi_codec()


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", HEX_KEY)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SEARCH_SALT)


def _seal(payload: bytes, *, key_id: str = "k1") -> str:
    return f"enc:v1:{key_id}:" + base64.urlsafe_b64encode(payload).decode().rstrip("=")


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


@pytest.fixture
def codec():
    return PHICodec(active_key_id="k1", keys={"k1": KEY}, search_salt=SALT, allow_plaintext=False)


def test_mvp_055_round_trip_and_envelope(codec):
    ciphertext = codec.encrypt(
        "I took all my pills", field="safety_assessments.content", owner_id=OWNER
    )
    assert ciphertext.startswith("enc:v1:k1:")
    assert "pills" not in ciphertext
    assert (
        codec.decrypt(ciphertext, field="safety_assessments.content", owner_id=OWNER)
        == "I took all my pills"
    )


def test_mvp_055_nonce_is_random(codec):
    assert codec.encrypt("same", field="f", owner_id=OWNER) != codec.encrypt(
        "same", field="f", owner_id=OWNER
    )


def test_mvp_055_aad_binds_owner_and_field(codec):
    ciphertext = codec.encrypt("x", field="users.email", owner_id=OWNER)
    with pytest.raises(PHIDecryptError):
        codec.decrypt(ciphertext, field="users.email", owner_id=uuid.uuid4())
    with pytest.raises(PHIDecryptError):
        codec.decrypt(ciphertext, field="users.bio", owner_id=OWNER)


def test_mvp_055_owner_id_forms_are_equivalent(codec):
    ciphertext = codec.encrypt("x", field="f", owner_id=OWNER)
    assert codec.decrypt(ciphertext, field="f", owner_id=str(OWNER).upper()) == "x"


def test_mvp_055_none_passthrough(codec):
    assert codec.encrypt(None, field="f", owner_id=OWNER) is None
    assert codec.decrypt(None, field="f", owner_id=OWNER) is None


def test_mvp_055_plaintext_rejected_when_strict(codec):
    with pytest.raises(PHIDecryptError):
        codec.decrypt("plain text", field="f", owner_id=OWNER)


def test_mvp_055_plaintext_tolerated_in_dev():
    dev = PHICodec(active_key_id="k1", keys={"k1": KEY}, search_salt=SALT, allow_plaintext=True)
    assert dev.decrypt("plain text", field="f", owner_id=OWNER) == "plain text"


def test_mvp_055_search_hash_is_deterministic_and_purpose_scoped(codec):
    first = codec.search_hash("alice@example.test", purpose="users.email")
    assert first == codec.search_hash("alice@example.test", purpose="users.email")
    assert len(first) == 64
    assert first != codec.search_hash("alice@example.test", purpose="other")


def test_mvp_055_field_helpers_round_trip(codec):
    row = {"id": OWNER, "email": "a@b.test", "bio": None, "role": "user"}
    encrypted = codec.encrypt_fields(row, ["email", "bio"], owner_id=OWNER)
    assert (
        encrypted["email"].startswith("enc:v1:k1:")
        and encrypted["bio"] is None
        and encrypted["role"] == "user"
    )
    before = dict(encrypted)
    assert codec.decrypt_fields(encrypted, ["email", "bio"], owner_id=OWNER) == row
    assert encrypted == before  # the caller's stored row never turns into clear text
    with pytest.raises(TypeError):
        codec.encrypt_fields({"n": 5}, ["n"], owner_id=OWNER)


def test_mvp_055_get_phi_codec_strict_without_key_raises(monkeypatch, tmp_path):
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
    try:
        with pytest.raises(PHIConfigError):
            get_phi_codec()
    finally:
        reset_phi_codec()


def test_mvp_055_get_phi_codec_is_a_singleton_with_env_key_id(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "search-salt-for-tests-0123456789")
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "k7")
    monkeypatch.delenv("ENCRYPTION_RETIRED_KEYS_JSON", raising=False)
    reset_phi_codec()
    try:
        first = get_phi_codec()
        assert first is get_phi_codec()
        assert first.active_key_id == "k7"
        assert first.encrypt("x", field="f", owner_id=OWNER).startswith("enc:v1:k7:")
    finally:
        reset_phi_codec()


def test_mvp_187_one_key_derivation_per_key_id(monkeypatch):
    import solace_security.phi_codec as phi_codec

    calls = []
    real = phi_codec._derive_data_key
    monkeypatch.setattr(
        phi_codec,
        "_derive_data_key",
        lambda master, key_id: calls.append(key_id) or real(master, key_id),
    )
    codec = PHICodec(active_key_id="k1", keys={"k1": KEY}, search_salt=SALT, allow_plaintext=False)
    for _ in range(500):
        codec.decrypt(codec.encrypt("note", field="f", owner_id=OWNER), field="f", owner_id=OWNER)
    assert calls == ["k1"]


def test_mvp_187_2000_round_trips_under_two_seconds(codec):
    start = time.perf_counter()
    for _ in range(2000):
        codec.decrypt(
            codec.encrypt("x" * 200, field="f", owner_id=OWNER), field="f", owner_id=OWNER
        )
    assert time.perf_counter() - start < 2.0


# --- addenda from W2-readiness.md: strictness, error types, envelope checks, constructor checks ---


def test_mvp_055_errors_are_not_value_errors():
    """The runtime maps every ValueError to 400 BAD_REQUEST; a failed decrypt must stay a 500."""
    assert not issubclass(PHIDecryptError, ValueError)
    assert not issubclass(PHIConfigError, ValueError)


def test_mvp_055_envelope_matches_the_if13_derivation_and_aad(codec):
    """The stored format is a contract: rows written today must open with the documented formula."""
    payload = codec.encrypt("caf\u00e9", field="users.email", owner_id=str(OWNER).upper()).split(
        ":", 3
    )[3]
    assert "=" not in payload
    raw = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
    data_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"solace-phi:k1").derive(
        KEY
    )
    assert (
        AESGCM(data_key).decrypt(raw[:12], raw[12:], f"users.email:{OWNER}".encode()).decode()
        == "caf\u00e9"
    )
    expected = hmac.new(SALT, b"users.email\x1falice@example.test", hashlib.sha256).hexdigest()
    assert codec.search_hash("alice@example.test", purpose="users.email") == expected


def test_mvp_055_own_strict_under_a_lax_bare_environment_refuses_plaintext(configured, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    codec = get_phi_codec(strict=True)
    with pytest.raises(PHIDecryptError):
        codec.decrypt("plain text", field="users.email", owner_id=OWNER)


def test_mvp_055_strict_bare_environment_beats_a_lax_argument(configured, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "staging")
    settings = EncryptionSettings()
    for codec in (get_phi_codec(strict=False), PHICodec.from_settings(settings, strict=False)):
        with pytest.raises(PHIDecryptError):
            codec.decrypt("plain text", field="users.email", owner_id=OWNER)


def test_mvp_055_lax_singleton_is_upgraded_and_never_downgraded(configured):
    lax = get_phi_codec()
    assert lax.decrypt("plain text", field="users.email", owner_id=OWNER) == "plain text"
    strict = get_phi_codec(strict=True)
    assert strict is not lax
    for later in (get_phi_codec(), get_phi_codec(strict=False), get_phi_codec(strict=True)):
        assert later is strict
    with pytest.raises(PHIDecryptError):
        strict.decrypt("plain text", field="users.email", owner_id=OWNER)
    ciphertext = lax.encrypt("written before the upgrade", field="users.email", owner_id=OWNER)
    assert (
        strict.decrypt(ciphertext, field="users.email", owner_id=OWNER)
        == "written before the upgrade"
    )


def test_mvp_055_lax_singleton_is_upgraded_by_a_strict_bare_environment(configured, monkeypatch):
    lax = get_phi_codec()
    monkeypatch.setenv("ENVIRONMENT", "production")
    strict = get_phi_codec()
    assert strict is not lax
    with pytest.raises(PHIDecryptError):
        strict.decrypt("plain text", field="users.email", owner_id=OWNER)


def test_mvp_055_failed_strict_upgrade_does_not_fall_back_to_the_lax_codec(configured, monkeypatch):
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "short")
    get_phi_codec()
    with pytest.raises(PHIConfigError):
        get_phi_codec(strict=True)
    with pytest.raises(PHIConfigError):
        get_phi_codec()


def test_mvp_055_config_failure_is_not_cached(monkeypatch):
    with pytest.raises(PHIConfigError):
        get_phi_codec()
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", HEX_KEY)
    assert get_phi_codec().active_key_id == "k1"


def test_mvp_187_concurrent_first_use_builds_one_codec(configured, monkeypatch):
    import solace_security.phi_codec as phi_codec

    calls = []
    real = phi_codec._derive_data_key

    def slow(master, key_id):
        calls.append(key_id)
        time.sleep(0.05)
        return real(master, key_id)

    monkeypatch.setattr(phi_codec, "_derive_data_key", slow)
    barrier = threading.Barrier(8)
    seen = []

    def worker():
        barrier.wait()
        seen.append(get_phi_codec())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls == ["k1"]
    assert len(seen) == 8 and len(set(map(id, seen))) == 1


def test_mvp_055_strict_argument_refuses_a_raw_master_key(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", RAW_KEY)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SEARCH_SALT)
    assert get_phi_codec().active_key_id == "k1"  # accepted outside strict
    with pytest.raises(PHIConfigError, match="ENCRYPTION_MASTER_KEY") as exc:
        get_phi_codec(strict=True)
    assert RAW_KEY not in _rendered(exc.value)


@pytest.mark.parametrize("salt", [None, "", "short-salt-0123", " " * 32])
def test_mvp_055_strict_requires_a_search_salt_of_16_bytes(monkeypatch, salt):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", HEX_KEY)
    if salt is not None:
        monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", salt)
    assert (
        get_phi_codec().encrypt("x", field="users.email", owner_id=OWNER).startswith("enc:v1:k1:")
    )
    reset_phi_codec()
    with pytest.raises(PHIConfigError, match="ENCRYPTION_SEARCH_HASH_SALT") as exc:
        get_phi_codec(strict=True)
    if salt and salt.strip():
        assert salt not in _rendered(exc.value)
    with pytest.raises(PHIConfigError):
        PHICodec(
            active_key_id="k1",
            keys={"k1": KEY},
            search_salt=(salt or "").encode(),
            allow_plaintext=False,
        )


@pytest.mark.parametrize("salt", ["s" * 16, "\u00e9" * 8])
def test_mvp_055_strict_accepts_a_search_salt_of_exactly_16_bytes(monkeypatch, salt):
    """The limit is inclusive and counts UTF-8 bytes, not characters."""
    assert len(salt.encode()) == 16
    PHICodec(active_key_id="k1", keys={"k1": KEY}, search_salt=salt.encode(), allow_plaintext=False)
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", HEX_KEY)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", salt)
    assert get_phi_codec(strict=True).active_key_id == "k1"


@pytest.mark.parametrize("key_id", ["k", "k" * 32, "Key_2026-12"])
def test_mvp_055_every_valid_key_id_works_from_settings_to_envelope(
    configured, monkeypatch, key_id
):
    """Settings, constructor and envelope parser must accept the same ids, or rows become unreadable."""
    monkeypatch.setenv("ENCRYPTION_KEY_ID", key_id)
    codec = get_phi_codec(strict=True)
    ciphertext = codec.encrypt("x", field="users.bio", owner_id=OWNER)
    assert ciphertext.startswith(f"enc:v1:{key_id}:")
    assert codec.decrypt(ciphertext, field="users.bio", owner_id=OWNER) == "x"


@pytest.mark.parametrize("key_id", ["", "bad:id", "k 1", "k1\n", "k" * 33, HEX_KEY])
def test_mvp_055_bad_encryption_key_id_is_a_config_error_without_the_value(
    configured, monkeypatch, key_id
):
    monkeypatch.setenv("ENCRYPTION_KEY_ID", key_id)
    with pytest.raises(PHIConfigError, match="key_id") as exc:
        get_phi_codec()
    if key_id:
        assert key_id not in _rendered(exc.value)


def test_mvp_055_bad_master_key_never_reaches_the_error(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "not-a-valid-master-key-value")
    with pytest.raises(PHIConfigError, match="ENCRYPTION_MASTER_KEY") as exc:
        get_phi_codec()
    assert "not-a-valid-master-key-value" not in _rendered(exc.value)


def test_mvp_055_undecodable_search_salt_never_reaches_the_error(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", HEX_KEY)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SEARCH_SALT + "\udcff")
    with pytest.raises(PHIConfigError, match="ENCRYPTION_SEARCH_HASH_SALT") as exc:
        get_phi_codec()
    assert SEARCH_SALT not in _rendered(exc.value)


def test_mvp_055_undecodable_env_file_never_reaches_the_error(tmp_path):
    """UnicodeDecodeError keeps the whole file, keys included, in ``.object``."""
    (tmp_path / ".env").write_bytes(b"ENCRYPTION_MASTER_KEY=" + HEX_KEY.encode() + b"\n\xff\n")
    with pytest.raises(PHIConfigError, match="UnicodeDecodeError$") as exc:
        get_phi_codec()
    assert HEX_KEY not in _rendered(exc.value)


@pytest.mark.parametrize(
    ("active", "keys"),
    [
        ("k1", {}),
        ("k2", {"k1": KEY}),
        ("k1", {"k1": KEY[:31]}),
        ("k1", {"k1": KEY + b"x"}),
        ("k1", {"k1": "a" * 32}),
        ("k1", {"k1": KEY, "bad:id": KEY}),
        ("k1", {"k1": KEY, "k2": b"short"}),
        ("k1\n", {"k1\n": KEY}),
    ],
)
def test_mvp_055_constructor_refuses_a_bad_keyring(active, keys):
    with pytest.raises(PHIConfigError) as exc:
        PHICodec(active_key_id=active, keys=keys, search_salt=SALT, allow_plaintext=False)
    assert "bad:id" not in str(exc.value)


def test_mvp_055_keyring_is_copied_and_never_rendered():
    keys = {"k1": KEY}
    codec = PHICodec(active_key_id="k1", keys=keys, search_salt=SALT, allow_plaintext=False)
    ciphertext = codec.encrypt("x", field="users.email", owner_id=OWNER)
    keys.clear()
    assert codec.decrypt(ciphertext, field="users.email", owner_id=OWNER) == "x"
    assert repr(KEY) not in repr(codec) and repr(SALT) not in repr(codec)


@pytest.mark.parametrize("allow_plaintext", [True, False])
@pytest.mark.parametrize(
    "value",
    [
        "enc:v1:",
        "enc:v1:k1",
        "enc:v1:k1:",
        "enc:v1:Jane Doe called:about her pills",
        "enc:v1:Jane:about her pills",
        "enc:v1:" + "k" * 33 + ":" + "A" * 40,
        _seal(b"x" * 27),
        _seal(b"x" * 28) + "=",
        _seal(b"x" * 28)[:-2] + "!!",
        "enc:v1:k1:" + "A" * 41,
        _seal(b"x" * 28) + "\n",
    ],
)
def test_mvp_055_malformed_envelope_is_refused_and_never_echoed(value, allow_plaintext):
    codec = PHICodec(
        active_key_id="k1", keys={"k1": KEY}, search_salt=SALT, allow_plaintext=allow_plaintext
    )
    with pytest.raises(PHIDecryptError) as exc:
        codec.decrypt(value, field="users.bio", owner_id=OWNER)
    assert str(exc.value) == "malformed ciphertext for field users.bio"
    assert "Jane" not in _rendered(exc.value)


def test_mvp_055_unknown_key_id_and_tampering_are_named(codec):
    ciphertext = codec.encrypt("I took all my pills", field="users.bio", owner_id=OWNER)
    with pytest.raises(PHIDecryptError, match="^unknown key id k9$"):
        codec.decrypt(ciphertext.replace(":k1:", ":k9:"), field="users.bio", owner_id=OWNER)
    flipped = ciphertext[:20] + ("A" if ciphertext[20] != "A" else "B") + ciphertext[21:]
    with pytest.raises(
        PHIDecryptError, match="^ciphertext authentication failed for field users.bio$"
    ):
        codec.decrypt(flipped, field="users.bio", owner_id=OWNER)


def test_mvp_055_key_ids_do_not_share_a_data_key():
    """Relabelling a row with another id must fail, even when both ids hold the same master key."""
    codec = PHICodec(
        active_key_id="k1", keys={"k1": KEY, "k2": KEY}, search_salt=SALT, allow_plaintext=False
    )
    ciphertext = codec.encrypt("x", field="users.bio", owner_id=OWNER)
    with pytest.raises(PHIDecryptError, match="authentication failed"):
        codec.decrypt(ciphertext.replace(":k1:", ":k2:"), field="users.bio", owner_id=OWNER)


@pytest.mark.parametrize("operation", ["encrypt", "decrypt"])
@pytest.mark.parametrize(
    ("field", "owner", "error"),
    [
        ("", OWNER, ValueError),
        ("  ", OWNER, ValueError),
        ("users:email", OWNER, ValueError),
        ("users.email", "", ValueError),
        ("users.email", "  ", ValueError),
        ("users.email", None, TypeError),
        ("users.email", 7, TypeError),
        (None, OWNER, TypeError),
    ],
)
def test_mvp_055_unbound_field_or_owner_is_refused(operation, field, owner, error):
    codec = PHICodec(active_key_id="k1", keys={"k1": KEY}, search_salt=SALT, allow_plaintext=True)
    with pytest.raises(error):
        getattr(codec, operation)("x", field=field, owner_id=owner)


def test_mvp_055_uuid_owner_is_canonical_in_every_spelling(codec):
    """OWNER above holds no letters, so its upper-case form alone proves nothing."""
    owner = uuid.UUID("abcdefab-cdef-4abc-8def-abcdefabcdef")
    ciphertext = codec.encrypt("x", field="users.bio", owner_id=str(owner).upper())
    for spelling in (owner, str(owner), owner.hex, f"{{{owner}}}"):
        assert codec.decrypt(ciphertext, field="users.bio", owner_id=spelling) == "x"


def test_mvp_055_non_uuid_owner_round_trips_exactly(codec):
    ciphertext = codec.encrypt("x", field="users.bio", owner_id="System:Job")
    assert codec.decrypt(ciphertext, field="users.bio", owner_id="System:Job") == "x"
    with pytest.raises(PHIDecryptError):
        codec.decrypt(ciphertext, field="users.bio", owner_id="system:job")


@pytest.mark.parametrize("operation", ["encrypt", "decrypt"])
@pytest.mark.parametrize("value", [5, b"pills", ["pills"]])
def test_mvp_055_non_text_value_is_a_type_error_without_the_value(codec, operation, value):
    with pytest.raises(TypeError) as exc:
        getattr(codec, operation)(value, field="users.bio", owner_id=OWNER)
    assert "pills" not in str(exc.value)


def test_mvp_055_unencodable_text_never_reaches_the_error(codec):
    """UnicodeEncodeError keeps the whole plaintext in ``.object``."""
    text = "I took all my pills \ud800"
    with pytest.raises(ValueError, match="users.bio") as exc:
        codec.encrypt(text, field="users.bio", owner_id=OWNER)
    assert "pills" not in _rendered(exc.value)
    with pytest.raises(ValueError) as exc:
        codec.search_hash(text, purpose="users.bio")
    assert "pills" not in _rendered(exc.value)


def test_mvp_055_authentic_but_undecodable_bytes_never_reach_the_error(codec):
    """UnicodeDecodeError is a ValueError (a 400) and keeps the whole plaintext in ``.object``."""
    data_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"solace-phi:k1").derive(
        KEY
    )
    nonce = b"n" * 12
    sealed = nonce + AESGCM(data_key).encrypt(
        nonce, b"I took all my pills \xff", f"users.bio:{OWNER}".encode()
    )
    with pytest.raises(PHIDecryptError, match="^malformed ciphertext for field users.bio$") as exc:
        codec.decrypt(_seal(sealed), field="users.bio", owner_id=OWNER)
    assert "pills" not in _rendered(exc.value)


def test_mvp_055_empty_and_envelope_like_text_round_trip(codec):
    for text in ("", "enc:v1:k1:not really", "\u0000 \U0001f600"):
        ciphertext = codec.encrypt(text, field="users.bio", owner_id=OWNER)
        assert codec.decrypt(ciphertext, field="users.bio", owner_id=OWNER) == text


@pytest.mark.parametrize("purpose", ["", " ", "users\x1femail"])
def test_mvp_055_search_hash_refuses_an_ambiguous_purpose(codec, purpose):
    with pytest.raises(ValueError):
        codec.search_hash("alice@example.test", purpose=purpose)


def test_mvp_055_field_helpers_refuse_a_missing_column(codec):
    """A mistyped column name must not leave the real column in clear text without a sign."""
    row = {"email": "a@b.test"}
    with pytest.raises(KeyError):
        codec.encrypt_fields(row, ["emial"], owner_id=OWNER)
    with pytest.raises(KeyError):
        codec.decrypt_fields(row, ["emial"], owner_id=OWNER)
    assert codec.encrypt_fields(row, ["email"], owner_id=OWNER) is not row
    assert row == {"email": "a@b.test"}


def test_mvp_055_field_helpers_bind_the_column_key(codec):
    encrypted = codec.encrypt_fields({"email": "a@b.test"}, ["email"], owner_id=OWNER)
    assert codec.decrypt(encrypted["email"], field="email", owner_id=OWNER) == "a@b.test"


def test_mvp_055_module_level_helpers_use_the_singleton(configured):
    row = {"email": "a@b.test", "role": "user"}
    encrypted = encrypt_fields(row, ["email"], owner_id=OWNER)
    assert get_phi_codec().decrypt(encrypted["email"], field="email", owner_id=OWNER) == "a@b.test"
    before = dict(encrypted)
    assert decrypt_fields(encrypted, ["email"], owner_id=OWNER) == row
    assert encrypted == before


def test_mvp_055_settings_key_id_defaults_to_k1_and_legacy_strictness_follows_if01(monkeypatch):
    assert EncryptionSettings(master_key=SecretStr(HEX_KEY)).key_id == "k1"
    seen = []
    monkeypatch.setattr(
        "solace_security.production_guards.is_strict_environment",
        lambda env=None: seen.append(env) or True,
    )
    assert encryption._strict_environment() is True
    assert seen == [None]
