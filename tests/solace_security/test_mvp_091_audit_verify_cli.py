"""MVP-091: the verify CLI reports the chain state with a stable stdout line and exit code."""
from __future__ import annotations

import asyncio
import json
import time

import pytest

import solace_security.audit_runtime as ar

KEY = "audit-key-A-" + "a" * 32


async def _pool_factory():
    return object()  # verify_chain_on is replaced below, so no query runs


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    ar.reset_audit_runtime()
    yield
    ar.reset_audit_runtime()


def _result(ok, first_bad_seq=None):
    return ar.ChainVerification(ok=ok, checked=7, first_bad_seq=first_bad_seq,
                                reason="ok" if ok else "hash_mismatch", tip_seq=7, tip_hash="a" * 64)


def _stub(monkeypatch, result, seen):
    async def fake(pool, keyring, *, start_seq=None, end_seq=None, batch_size=1000):
        seen.append(start_seq)
        return result

    monkeypatch.setattr(ar, "verify_chain_on", fake)


def _last_stdout_line(capsys):
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _last_lines(capsys):
    """The last line of stdout and of stderr, and everything printed."""
    captured = capsys.readouterr()
    return (json.loads(captured.out.strip().splitlines()[-1]), json.loads(captured.err.strip().splitlines()[-1]),
            captured.out + captured.err)


def test_mvp_091_cli_intact_chain_exits_zero(monkeypatch, capsys):
    seen = []
    _stub(monkeypatch, _result(True), seen)
    assert ar.main(["verify"], pool_factory=_pool_factory) == 0
    assert _last_stdout_line(capsys) == {"ok": True, "first_bad_seq": None}
    assert seen == [None]


def test_mvp_091_cli_broken_chain_exits_one_and_names_the_row(monkeypatch, capsys):
    seen = []
    _stub(monkeypatch, _result(False, first_bad_seq=5), seen)
    assert ar.main(["verify", "--start-seq", "3"], pool_factory=_pool_factory) == 1
    assert _last_stdout_line(capsys) == {"ok": False, "first_bad_seq": 5}
    assert seen == [3]


def test_mvp_091_cli_config_error_exits_one_without_echoing_the_key(monkeypatch, capsys):
    monkeypatch.setenv("AUDIT_HMAC_KEY", "short-key")
    assert ar.main(["verify"], pool_factory=_pool_factory) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out.strip().splitlines()[-1]) == {"ok": False, "first_bad_seq": None}
    assert "short-key" not in captured.out + captured.err


def test_mvp_091_cli_database_error_exits_one(capsys):
    async def broken():
        raise ConnectionError("db down")

    assert ar.main(["verify"], pool_factory=broken) == 1
    assert _last_stdout_line(capsys) == {"ok": False, "first_bad_seq": None}


@pytest.mark.parametrize(("ok", "gauge"), [(True, "1.0"), (False, "0.0")])
def test_mvp_091_cli_textfile_holds_both_gauges(monkeypatch, tmp_path, ok, gauge):
    _stub(monkeypatch, _result(ok, first_bad_seq=None if ok else 2), [])
    target = tmp_path / "solace_audit.prom"
    ar.main(["verify", "--textfile", str(target)], pool_factory=_pool_factory)
    text = target.read_text(encoding="utf-8")
    assert f"solace_audit_chain_verify_ok {gauge}" in text
    assert "solace_audit_chain_tip_seq 7.0" in text


@pytest.mark.parametrize("argv", [
    ["verify", "--start-seq", "x"], [], ["check"], ["verify", "--unknown"], ["verify", "--start", "3"],
    ["verify", "--expect-tip", "7"], ["verify", "--expect-tip", "7:abc"], ["verify", "--expect-tip", "x:" + "a" * 64],
    ["verify", "--expect-tip", "7:" + "a" * 64 + "\n"],
])
def test_mvp_091_cli_rejects_an_invalid_command_line(argv):
    with pytest.raises(SystemExit) as exc:
        ar.main(argv, pool_factory=_pool_factory)
    assert exc.value.code == 2


# --- the diagnostic line on stderr ---------------------------------------------------------------------------------


def test_mvp_091_cli_stderr_says_what_was_checked(monkeypatch, capsys):
    _stub(monkeypatch, _result(False, first_bad_seq=5), [])
    ar.main(["verify"], pool_factory=_pool_factory)
    assert _last_lines(capsys)[1] == {
        "event": "audit_chain_verify_cli", "reason": "hash_mismatch", "checked": 7, "tip_seq": 7, "tip_hash": "a" * 64,
        "tip_regressed": None, "error": None}


def test_mvp_091_cli_an_empty_trail_passes_and_says_that_nothing_was_checked(monkeypatch, capsys, tmp_path):
    _stub(monkeypatch, ar.ChainVerification(True, 0, None, "ok", None, None), [])
    target = tmp_path / "solace_audit.prom"
    assert ar.main(["verify", "--textfile", str(target)], pool_factory=_pool_factory) == 0
    out, err, _ = _last_lines(capsys)
    assert out == {"ok": True, "first_bad_seq": None}
    assert (err["checked"], err["tip_seq"]) == (0, None)
    assert "solace_audit_chain_tip_seq 0.0" in target.read_text(encoding="utf-8")


@pytest.mark.parametrize(("variable", "value"), [
    ("AUDIT_HMAC_KEY", ""), ("AUDIT_HMAC_KEY", "secret-text"), ("AUDIT_HMAC_RETIRED_KEYS_JSON", "[secret-text"),
    ("AUDIT_HMAC_RETIRED_KEYS_JSON", '["secret-text"]'),
])
def test_mvp_091_cli_a_configuration_error_is_named_by_type_only(monkeypatch, capsys, tmp_path, variable, value):
    monkeypatch.setenv(variable, value)
    target = tmp_path / "solace_audit.prom"
    assert ar.main(["verify", "--textfile", str(target)], pool_factory=_pool_factory) == 1
    out, err, printed = _last_lines(capsys)
    assert out == {"ok": False, "first_bad_seq": None}
    assert err == {"event": "audit_chain_verify_cli", "reason": "config_error", "checked": 0, "tip_seq": None,
                   "tip_hash": None, "tip_regressed": None, "error": "AuditConfigError"}
    assert "secret-text" not in printed
    assert KEY not in printed
    text = target.read_text(encoding="utf-8")  # an old file would still say 1
    assert "solace_audit_chain_verify_ok 0.0" in text
    assert "solace_audit_chain_tip_seq 0.0" in text


def test_mvp_091_cli_a_database_error_is_named_by_type_only(monkeypatch, capsys):
    async def fails(*_args, **_kwargs):
        raise ConnectionError("postgresql://solace_app:pw-text@db")

    monkeypatch.setattr(ar, "verify_chain_on", fails)
    assert ar.main(["verify"], pool_factory=_pool_factory) == 1
    out, err, printed = _last_lines(capsys)
    assert out == {"ok": False, "first_bad_seq": None}
    assert (err["reason"], err["error"]) == ("check_failed", "ConnectionError")
    assert "pw-text" not in printed


@pytest.mark.parametrize(("result", "first_bad_seq"), [(_result(True), None), (_result(False, 5), 5)])
def test_mvp_091_cli_a_result_that_cannot_be_written_is_not_a_success(monkeypatch, capsys, tmp_path, result, first_bad_seq):
    """The old file would go on saying 1, and exit 0 would hide it from the job that ran this."""
    _stub(monkeypatch, result, [])
    target = tmp_path / "missing" / "solace_audit.prom"
    assert ar.main(["verify", "--textfile", str(target)], pool_factory=_pool_factory) == 1
    out, err, _ = _last_lines(capsys)
    assert out == {"ok": False, "first_bad_seq": first_bad_seq}
    assert (err["reason"], err["error"], err["checked"]) == ("textfile_failed", "FileNotFoundError", 7)


# --- a tail that was cut off ---------------------------------------------------------------------------------------


def _stub_rows(monkeypatch, *rows, lookup_error=None, fault=None):
    """verify_chain_on over rows of (chain_seq, event_hash); the full check finds a break at row ``fault``."""
    async def fake(pool, keyring, *, start_seq=None, end_seq=None, batch_size=1000):
        if end_seq is not None and lookup_error is not None:
            raise lookup_error
        in_range = [row for row in rows if end_seq is None or row[0] <= end_seq]
        tip_seq, tip_hash = in_range[-1] if in_range else (None, None)
        if end_seq is None and fault is not None:
            return ar.ChainVerification(False, 1, fault, "hash_mismatch", tip_seq, tip_hash)
        return ar.ChainVerification(True, len(in_range), None, "ok", tip_seq, tip_hash)

    monkeypatch.setattr(ar, "verify_chain_on", fake)


OLD_TIP = "5:" + "e" * 64


@pytest.mark.parametrize("rows", [
    [(5, "e" * 64)],
    [(5, "e" * 64), (6, "f" * 64)],
])
def test_mvp_091_cli_an_earlier_tip_that_is_still_there_passes(monkeypatch, capsys, rows):
    _stub_rows(monkeypatch, *rows)
    assert ar.main(["verify", "--expect-tip", OLD_TIP], pool_factory=_pool_factory) == 0
    out, err, _ = _last_lines(capsys)
    assert out == {"ok": True, "first_bad_seq": None}
    assert (err["reason"], err["tip_seq"], err["tip_hash"]) == ("ok", *rows[-1])
    assert err["tip_regressed"] is False


@pytest.mark.parametrize("rows", [
    [(3, "c" * 64)],  # the last rows deleted
    [(3, "c" * 64), (6, "f" * 64)],  # and one written since: the tip is higher than before
    [(5, "0" * 64)],  # signed again
    [],
])
def test_mvp_091_cli_an_earlier_tip_that_is_gone_is_reported(monkeypatch, capsys, tmp_path, rows):
    _stub_rows(monkeypatch, *rows)
    target = tmp_path / "solace_audit.prom"
    argv = ["verify", "--expect-tip", OLD_TIP, "--textfile", str(target)]
    assert ar.main(argv, pool_factory=_pool_factory) == 1
    out, err, _ = _last_lines(capsys)
    assert out == {"ok": False, "first_bad_seq": 5}
    assert (err["reason"], err["tip_seq"]) == ("tip_regressed", rows[-1][0] if rows else None)
    assert err["tip_regressed"] is True
    assert "solace_audit_chain_verify_ok 0.0" in target.read_text(encoding="utf-8")


@pytest.mark.parametrize(("rows", "tip_regressed"), [
    ([(2, "b" * 64), (5, "e" * 64)], False),
    ([(2, "b" * 64), (5, "e" * 64), (6, "f" * 64)], False),
    ([(2, "b" * 64), (6, "f" * 64)], True),  # a break and a cut tail: two facts, and both are told
    ([(2, "b" * 64), (5, "0" * 64)], True),
])
def test_mvp_091_cli_a_broken_chain_keeps_its_own_reason(monkeypatch, capsys, rows, tip_regressed):
    """A damaged row stays damaged, so a cut that only an intact chain shows would never be seen."""
    _stub_rows(monkeypatch, *rows, fault=2)
    assert ar.main(["verify", "--expect-tip", OLD_TIP], pool_factory=_pool_factory) == 1
    out, err, _ = _last_lines(capsys)
    assert (out["first_bad_seq"], err["reason"]) == (2, "hash_mismatch")
    assert (err["tip_regressed"], err["tip_seq"], err["error"]) == (tip_regressed, rows[-1][0], None)


def test_mvp_091_cli_without_an_earlier_tip_nothing_is_said_about_it(monkeypatch, capsys):
    for fault in (None, 2):
        _stub_rows(monkeypatch, (6, "f" * 64), fault=fault, lookup_error=AssertionError("no lookup was asked for"))
        ar.main(["verify"], pool_factory=_pool_factory)
        err = _last_lines(capsys)[1]
        assert (err["tip_regressed"], err["error"]) == (None, None)


def test_mvp_091_cli_a_broken_chain_is_reported_when_the_tip_lookup_fails(monkeypatch, capsys):
    """The break is proven. The error says why the second question has no answer."""
    _stub_rows(monkeypatch, (2, "b" * 64), (6, "f" * 64), fault=2, lookup_error=ConnectionError("pw-text"))
    assert ar.main(["verify", "--expect-tip", OLD_TIP], pool_factory=_pool_factory) == 1
    out, err, printed = _last_lines(capsys)
    assert out == {"ok": False, "first_bad_seq": 2}
    assert (err["reason"], err["checked"], err["tip_seq"]) == ("hash_mismatch", 1, 6)
    assert (err["tip_regressed"], err["error"]) == (None, "ConnectionError")
    assert "pw-text" not in printed


def test_mvp_091_cli_an_earlier_tip_that_cannot_be_looked_up_is_not_a_success(monkeypatch, capsys):
    _stub_rows(monkeypatch, (6, "f" * 64), lookup_error=ConnectionError("pw-text"))
    assert ar.main(["verify", "--expect-tip", OLD_TIP], pool_factory=_pool_factory) == 1
    out, err, printed = _last_lines(capsys)
    assert out == {"ok": False, "first_bad_seq": None}
    assert (err["reason"], err["error"]) == ("check_failed", "ConnectionError")
    assert err["tip_regressed"] is None
    assert "pw-text" not in printed


def test_mvp_091_cli_the_rule_for_the_stored_tip_is_in_the_help_and_the_docstring(capsys):
    with pytest.raises(SystemExit):
        ar.main(["verify", "--help"], pool_factory=_pool_factory)
    assert "the last run that exited 0 with a tip_seq" in " ".join(capsys.readouterr().out.split())
    text = " ".join(ar.main.__doc__.split())
    assert "Replace the stored tip only after a run that exits 0 and has a ``tip_seq``" in text
    assert "Until there is one, leave the option out" in text


def test_mvp_091_cli_a_job_that_follows_the_rule_never_loses_the_last_good_tip(monkeypatch, capsys):
    """The nights of a new installation, an outage, a cut tail and the night after it."""
    stored = None

    def night(*rows, **stub):
        nonlocal stored
        _stub_rows(monkeypatch, *rows, **stub)
        argv = ["verify", *(["--expect-tip", stored] if stored else [])]
        code = ar.main(argv, pool_factory=_pool_factory)
        err = _last_lines(capsys)[1]
        if code == 0 and err["tip_seq"] is not None:
            stored = f"{err['tip_seq']}:{err['tip_hash']}"
        return code, err["reason"], err["tip_regressed"]

    assert night() == (0, "ok", None)  # an empty trail has no tip to store
    assert stored is None
    assert night((5, "e" * 64)) == (0, "ok", None)
    assert stored == OLD_TIP
    assert night((6, "f" * 64), lookup_error=ConnectionError()) == (1, "check_failed", None)
    assert night((3, "c" * 64), (7, "d" * 64), fault=3) == (1, "hash_mismatch", True)
    assert night((3, "c" * 64), (7, "d" * 64)) == (1, "tip_regressed", True)
    assert night((3, "c" * 64), (7, "d" * 64), (8, "a" * 64)) == (1, "tip_regressed", True)  # still told
    assert stored == OLD_TIP


# --- the process around it -----------------------------------------------------------------------------------------


class _Manager:
    """ConnectionPoolManager without a database."""

    closed = 0
    close_error: Exception | None = None

    @classmethod
    async def get_pool(cls, name):
        assert name == "default"
        return object()

    @classmethod
    async def close_all_pools(cls):
        cls.closed += 1
        if cls.close_error is not None:
            raise cls.close_error


@pytest.mark.parametrize("close_error", [None, ConnectionError("lost")])
def test_mvp_091_cli_uses_the_service_pool_and_closes_it(monkeypatch, capsys, close_error):
    from solace_infrastructure.database import connection_manager

    manager = type("Manager", (_Manager,), {"close_error": close_error})
    monkeypatch.setattr(connection_manager, "ConnectionPoolManager", manager)
    _stub(monkeypatch, _result(True), [])
    assert ar.main(["verify"]) == 0
    assert _last_stdout_line(capsys) == {"ok": True, "first_bad_seq": None}
    monkeypatch.setenv("AUDIT_HMAC_KEY", "")
    assert ar.main(["verify"]) == 1
    assert manager.closed == 2


def test_mvp_091_cli_does_not_wait_for_a_pool_that_never_closes(monkeypatch, capsys, tmp_path):
    from solace_infrastructure.database import connection_manager

    class Hanging(_Manager):
        @classmethod
        async def close_all_pools(cls):
            cls.closed += 1
            await asyncio.wait_for(asyncio.Event().wait(), 5)  # ends the test when the command has no limit

    assert ar._CLOSE_TIMEOUT_S == 10
    monkeypatch.setattr(ar, "_CLOSE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(connection_manager, "ConnectionPoolManager", Hanging)
    _stub(monkeypatch, _result(True), [])
    target = tmp_path / "solace_audit.prom"
    started = time.monotonic()
    assert ar.main(["verify", "--textfile", str(target)]) == 0
    assert time.monotonic() - started < 3
    assert _last_stdout_line(capsys) == {"ok": True, "first_bad_seq": None}
    assert "solace_audit_chain_verify_ok 1.0" in target.read_text(encoding="utf-8")
    assert Hanging.closed == 1


def test_mvp_091_cli_names_itself_as_the_writer(monkeypatch):
    names = []
    real = ar.configure_service_audit

    async def configure(service_name, pool, **kwargs):
        names.append(service_name)
        await real(service_name, pool, **kwargs)

    monkeypatch.setattr(ar, "configure_service_audit", configure)
    _stub(monkeypatch, _result(True), [])
    assert ar.main(["verify"], pool_factory=_pool_factory) == 0
    assert names == ["audit-verify-cli"]


@pytest.mark.parametrize("key", [KEY, "short"])
def test_mvp_091_cli_leaves_no_configuration_behind(monkeypatch, key):
    monkeypatch.setenv("AUDIT_HMAC_KEY", key)
    _stub(monkeypatch, _result(True), [])
    seen = []
    real_reset = ar.reset_audit_runtime
    monkeypatch.setattr(ar, "reset_audit_runtime", lambda: (seen.append(ar._runtime is not None), real_reset()))
    ar.main(["verify"], pool_factory=_pool_factory)
    assert seen == [key == KEY]
    assert ar._runtime is None
