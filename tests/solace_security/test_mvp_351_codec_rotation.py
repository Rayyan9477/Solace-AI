"""MVP-351: rotating ENCRYPTION_MASTER_KEY keeps old rows readable through key ids and retired keys."""

from __future__ import annotations

import base64
import json
import traceback
import uuid

import pytest

from solace_security.encryption import EncryptionSettings, create_encryptor
from solace_security.phi_codec import (
    PHICodec,
    PHIConfigError,
    PHIDecryptError,
    get_phi_codec,
    reset_phi_codec,
)

M1 = "11" * 32
M2 = "22" * 32
M3 = "33" * 32
M1_BASE64 = "base64:" + base64.b64encode(bytes.fromhex(M1)).decode()
M2_BASE64 = "base64:" + base64.b64encode(bytes.fromhex(M2)).decode()
MIXED = "ab" * 32
RAW = "raw-key-for-tests-of-32-bytes!!!"
RAW_LIKE_AN_ID = "raw_key_for_tests_of_32_bytes_ok"
SALT = "search-salt-for-tests-0123456789"
OWNER = uuid.UUID("11111111-2222-4333-8444-555555555555")
FIELD = "therapy_sessions.notes"
RETIRED = "ENCRYPTION_RETIRED_KEYS_JSON"


def _settings(**kwargs):
    return EncryptionSettings(_env_file=None, search_hash_salt=SALT, **kwargs)


def _rotated(retired, *, strict=True):
    return PHICodec.from_settings(
        _settings(master_key=M2, key_id="k2", retired_keys_json=retired), strict=strict
    )


def _written_by(master, key_id, text="old note"):
    """A row stored before the rotation, whatever ENCRYPTION_RETIRED_KEYS_JSON holds now."""
    settings = _settings(master_key=master, key_id=key_id, retired_keys_json="{}")
    codec = PHICodec.from_settings(settings, strict=True)
    return codec.encrypt(text, field=FIELD, owner_id=OWNER)


def _rendered(exc: BaseException) -> str:
    """Everything a logger could print: the traceback text plus each linked exception's attributes."""
    parts = ["".join(traceback.format_exception(exc))]
    current: BaseException | None = exc
    while current is not None:
        parts.append(repr(current.args) + repr(vars(current)) + repr(getattr(current, "doc", "")))
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env file is read
    monkeypatch.setenv("ENVIRONMENT", "production")
    for name in (
        "ENCRYPTION_MASTER_KEY",
        "ENCRYPTION_KEY_ID",
        "ENCRYPTION_RETIRED_KEYS_JSON",
        "ENCRYPTION_SEARCH_HASH_SALT",
    ):
        monkeypatch.delenv(name, raising=False)
    reset_phi_codec()
    yield
    reset_phi_codec()


def test_mvp_351_rotated_master_still_decrypts_old_rows():
    old = PHICodec.from_settings(_settings(master_key=M1, key_id="k1"), strict=True)
    ciphertext = old.encrypt("old note", field=FIELD, owner_id=OWNER)
    new = PHICodec.from_settings(
        _settings(master_key=M2, key_id="k2", retired_keys_json=json.dumps({"k1": M1})), strict=True
    )
    assert new.decrypt(ciphertext, field=FIELD, owner_id=OWNER) == "old note"
    assert new.encrypt("new note", field=FIELD, owner_id=OWNER).startswith("enc:v1:k2:")
    assert new.active_key_id == "k2"


def test_mvp_351_missing_retired_key_is_explicit():
    old = PHICodec.from_settings(_settings(master_key=M1, key_id="k1"), strict=True)
    ciphertext = old.encrypt("old note", field=FIELD, owner_id=OWNER)
    new = PHICodec.from_settings(_settings(master_key=M2, key_id="k2"), strict=True)
    with pytest.raises(PHIDecryptError, match="unknown key id"):
        new.decrypt(ciphertext, field=FIELD, owner_id=OWNER)


@pytest.mark.parametrize(
    "retired",
    ["not-json", json.dumps({"bad:id": M1}), json.dumps({"k1": "short"}), json.dumps({"k2": M1})],
)
def test_mvp_351_invalid_retired_keys_are_config_errors(retired):
    with pytest.raises(PHIConfigError) as exc:
        PHICodec.from_settings(
            _settings(master_key=M2, key_id="k2", retired_keys_json=retired), strict=True
        )
    assert M1 not in str(exc.value)


def test_mvp_351_retired_keys_never_rendered():
    settings = _settings(master_key=M2, key_id="k2", retired_keys_json=json.dumps({"k1": M1}))
    assert settings.retired_keys_json.get_secret_value() == json.dumps({"k1": M1})
    for text in (repr(settings), str(settings.model_dump()), settings.model_dump_json()):
        assert M1 not in text


# --- addenda from W2-readiness.md ---


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("blank", [None, "", "  ", "\n", "{}", " {} "])
def test_mvp_351_blank_means_no_retired_key(monkeypatch, blank, strict):
    """docker-compose.yml passes the empty string when no key is retired."""
    monkeypatch.setenv("ENVIRONMENT", "production" if strict else "development")
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", M2)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "k2")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    if blank is not None:
        monkeypatch.setenv(RETIRED, blank)
    codec = get_phi_codec()
    ciphertext = codec.encrypt("x", field=FIELD, owner_id=OWNER)
    assert codec.decrypt(ciphertext, field=FIELD, owner_id=OWNER) == "x"
    with pytest.raises(PHIDecryptError, match="unknown key id k1"):
        codec.decrypt(_written_by(M1, "k1"), field=FIELD, owner_id=OWNER)


def test_mvp_351_two_rotations_through_the_environment(monkeypatch):
    """The deployed path: every value from ENCRYPTION_*, two retired keys, both accepted formats."""
    m2_base64 = "base64:" + base64.b64encode(bytes.fromhex(M2)).decode()
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", M3)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "k3")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    monkeypatch.setenv(RETIRED, json.dumps({"k1": M1, "k2": m2_base64}))
    codec = get_phi_codec()
    for ciphertext, note in (
        (_written_by(M1, "k1", "first"), "first"),
        (_written_by(M2, "k2", "second"), "second"),
        (codec.encrypt("third", field=FIELD, owner_id=OWNER), "third"),
    ):
        assert codec.decrypt(ciphertext, field=FIELD, owner_id=OWNER) == note


def test_mvp_351_retired_keys_only_decrypt():
    codec = _rotated(json.dumps({"k1": M1}))
    assert codec.active_key_id == "k2"
    row = codec.encrypt_fields({"notes": "x"}, ["notes"], owner_id=OWNER)
    assert row["notes"].startswith("enc:v1:k2:")
    without_retired = PHICodec.from_settings(_settings(master_key=M2, key_id="k2"), strict=True)
    assert without_retired.decrypt_fields(row, ["notes"], owner_id=OWNER) == {"notes": "x"}


def test_mvp_351_wrong_key_under_a_retired_id_does_not_decrypt():
    codec = _rotated(json.dumps({"k1": M3}))
    with pytest.raises(PHIDecryptError, match="authentication failed"):
        codec.decrypt(_written_by(M1, "k1"), field=FIELD, owner_id=OWNER)


def test_mvp_351_search_hash_survives_a_rotation():
    old = PHICodec.from_settings(_settings(master_key=M1, key_id="k1"), strict=True)
    new = _rotated(json.dumps({"k1": M1}))
    assert new.search_hash("a@b.test", purpose="users.email") == old.search_hash(
        "a@b.test", purpose="users.email"
    )


BAD_MAPS = {
    "not-json": ("not-json " + M1, "is not valid JSON"),
    "unclosed": ('{"k1": "' + M1 + '"', "is not valid JSON"),
    "trailing-text": ('{"k1": "' + M1 + '"} trailing', "is not valid JSON"),
    "too-deep": ("[" * 200_000, "is not valid JSON"),
    "list-of-pairs": (json.dumps([["k1", M1]]), "must be a JSON object"),
    "empty-list": ("[]", "must be a JSON object"),
    "bare-key": (json.dumps(M1), "must be a JSON object"),
    "null": ("null", "must be a JSON object"),
    "duplicate-id": (f'{{"k1": "{M1}", "k1": "{M3}"}}', "the same key id twice"),
    "duplicate-pair": (f'{{"k1": "{M1}", "k1": "{M1}"}}', "the same key id twice"),
    "duplicate-escaped-id": (f'{{"k1": "{M1}", "\\u006b1": "{M3}"}}', "the same key id twice"),
    "id-with-colon": (json.dumps({"bad:id": M1}), "an invalid key id"),
    "id-empty": (json.dumps({"": M1}), "an invalid key id"),
    "id-newline": (json.dumps({"k1\n": M1}), "an invalid key id"),
    "id-too-long": (json.dumps({"k" * 33: M1}), "an invalid key id"),
    "id-and-hex-key-swapped": (json.dumps({M1: "k1"}), "an invalid key id"),
    "id-and-raw-key-swapped": (json.dumps({RAW_LIKE_AN_ID: "k1"}), "an invalid master key"),
    "key-too-short": (json.dumps({"k1": M1[:-1]}), "an invalid master key"),
    "key-bad-base64": (json.dumps({"k1": "base64:" + M1}), "an invalid master key"),
    "key-not-unicode": (json.dumps({"k1": M1 + "\ud800"}), "an invalid master key"),
    "key-empty": (json.dumps({"k1": ""}), "an invalid master key"),
    "key-null": (json.dumps({"k1": None}), "an invalid master key"),
    "key-number": ('{"k1": ' + "1" * 64 + "}", "an invalid master key"),
    "key-list": (json.dumps({"k1": [M1]}), "an invalid master key"),
    "key-object": (json.dumps({"k1": {"k9": M1}}), "an invalid master key"),
    "second-key-bad": (json.dumps({"k1": M1, "k3": "short"}), "an invalid master key"),
    "active-id": (json.dumps({"k2": M1}), "the active key id"),
    "active-pair": (json.dumps({"k1": M1, "k2": M2}), "the active key id"),
    "active-key": (json.dumps({"k1": M2}), "the active master key"),
    "active-key-base64": (json.dumps({"k1": M2_BASE64}), "the active master key"),
    "active-key-second": (json.dumps({"k1": M1, "k3": M2}), "the active master key"),
    "equal-keys": (json.dumps({"k0": M1, "k1": M1}), "the same master key twice"),
    "equal-keys-hex-base64": (json.dumps({"k0": M1, "k1": M1_BASE64}), "the same master key twice"),
    "equal-keys-hex-case": (
        json.dumps({"k0": MIXED, "k1": MIXED.upper()}),
        "the same master key twice",
    ),
    "equal-keys-apart": (json.dumps({"k0": M1, "k1": M3, "k3": M1}), "the same master key twice"),
}


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "lax"])
@pytest.mark.parametrize("case", BAD_MAPS)
def test_mvp_351_bad_map_names_its_own_variable_and_never_a_value(monkeypatch, case, strict):
    """The operator must repair the right variable, and no key may reach a log or a chained error."""
    monkeypatch.setenv("ENVIRONMENT", "production" if strict else "development")
    retired, reason = BAD_MAPS[case]
    with pytest.raises(PHIConfigError, match=f"^{RETIRED} (holds )?{reason}") as exc:
        _rotated(retired, strict=strict)
    assert "ENCRYPTION_MASTER_KEY" not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__context__ is None
    for value in (
        *(M1, M1[:-1], M2, M3, M1_BASE64, M2_BASE64, MIXED, MIXED.upper()),
        *(RAW_LIKE_AN_ID, "bad:id"),
    ):
        assert value not in _rendered(exc.value)


def test_mvp_351_raw_retired_key_follows_the_strict_rule(monkeypatch):
    """A service that is strict on its own, under a lax bare ENVIRONMENT, refuses a raw key too."""
    monkeypatch.setenv("ENVIRONMENT", "development")
    raw = json.dumps({"k1": RAW})
    old = PHICodec.from_settings(_settings(master_key=RAW, key_id="k1"), strict=False)
    ciphertext = old.encrypt("old note", field=FIELD, owner_id=OWNER)
    codec = _rotated(raw, strict=False)
    assert codec.decrypt(ciphertext, field=FIELD, owner_id=OWNER) == "old note"
    with pytest.raises(PHIConfigError, match=RETIRED) as exc:
        _rotated(raw, strict=True)
    assert RAW not in _rendered(exc.value)


def test_mvp_351_renaming_the_id_without_a_new_key_is_refused(monkeypatch):
    """It looks like a rotation, and the old key would still protect every new row."""
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", M1)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "k2")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", SALT)
    monkeypatch.setenv(RETIRED, json.dumps({"k1": M1}))
    with pytest.raises(PHIConfigError, match=f"^{RETIRED} holds the active master key") as exc:
        get_phi_codec()
    assert M1 not in _rendered(exc.value)


@pytest.mark.parametrize(
    ("active", "retired", "reason"),
    [
        (RAW, {"k1": RAW.encode().hex()}, "the active master key"),
        (RAW.encode().hex(), {"k1": RAW}, "the active master key"),
        (M2, {"k0": RAW, "k1": RAW.encode().hex()}, "the same master key twice"),
    ],
)
def test_mvp_351_raw_and_hex_spellings_of_one_key_are_equal(monkeypatch, active, retired, reason):
    """The decoded bytes are compared, so the raw development format cannot hide a repeated key."""
    monkeypatch.setenv("ENVIRONMENT", "development")
    settings = _settings(master_key=active, key_id="k2", retired_keys_json=json.dumps(retired))
    with pytest.raises(PHIConfigError, match=f"^{RETIRED} holds {reason}") as exc:
        PHICodec.from_settings(settings, strict=False)
    for value in (RAW, RAW.encode().hex()):
        assert value not in _rendered(exc.value)


def test_mvp_351_bad_map_fails_the_codec_and_not_the_legacy_encryptor():
    """The legacy encryptor builds the same settings and never uses a retired key."""
    settings = _settings(master_key=M2, key_id="k2", retired_keys_json="not-json")
    assert create_encryptor(settings) is not None
    with pytest.raises(PHIConfigError, match=RETIRED):
        PHICodec.from_settings(settings, strict=True)
