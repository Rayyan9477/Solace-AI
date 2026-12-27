"""Make the password, the second factor and the Google links of accounts unusable after a restore (WS-03.F7, WS-08.F4).

    python -m scripts.end_credentials (--user-id UUID... | --list FILE) --operator NAME [--confirm]

A restore to an earlier time brings back every password and second factor that was replaced since, also one that was replaced
because somebody else had it. An operator runs this inside the user-service container before Caddy starts: see
docs/runbooks/backup-restore.md. It takes ``credentials`` of the list, without the accounts that are erased.

For each account it does what ``scripts.reset_mfa --reason compromised`` does, with ``restored`` as the reason in the audit
trail: the sessions and the links that set a password end, the second factor and every link to a Google account go, and the
password becomes one that nobody knows. Afterwards only a new link of "Forgot password" opens the account, clinicians and
admins enroll a new factor, and whoever signs in with Google links it again with the new password. No mail is sent, and none is
waited for. The status and the data stay.

Stdout has one line for each account: ``user_id``, ``result`` (``dry_run``, ``reset``, ``sessions_ended`` for one without a second
factor, ``no_account``, ``failed``), ``role``, ``on_call`` and ``google_links``, how many there were before the run. See
``scripts.account_batch`` for the rest and the exit codes.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from scripts import account_batch, reset_mfa
from scripts.account_batch import Command, Outcome
from scripts.reset_mfa import EXIT_NOT_FOUND, RESTORED, ResetCliError, ResetTools


def _listed(listed: Mapping[str, Any]) -> list[str]:
    erased = {row["user_id"] for row in listed["erased"]}
    return [row["user_id"] for row in listed["credentials"] if row["user_id"] not in erased]


async def _end(user_id: UUID, tools: ResetTools, args: argparse.Namespace) -> Outcome:
    named = argparse.Namespace(user_id=user_id, email=None, reason=RESTORED, operator=args.operator, confirm=args.confirm)
    try:
        report = await reset_mfa.reset(named, tools)
    except ResetCliError as exc:
        if exc.exit_code == EXIT_NOT_FOUND:
            return Outcome("no_account")
        raise
    except Exception as exc:  # the text can quote a row: class name only
        return Outcome("failed", failed=True, message=f"the account could not be read ({type(exc).__name__})")
    user = report.account.user
    return Outcome(report.result, failed=report.exit_code != 0, message=report.message,
                   facts={"role": user.role.value, "on_call": "yes" if user.is_on_call else "no",
                          "google_links": str(report.account.google_links)})


COMMAND = Command(
    name="end_credentials", description="Make the password and the second factor of accounts unusable after a restore.",
    listed=_listed, run_one=_end,
    dry_run="end every session, delete the second factor and the links to Google accounts, and make the password of each account "
            "unusable, so that only a new link of \"Forgot password\" opens it",
    done="these accounts open only with a new link of \"Forgot password\" now, and not with Google before the person has linked it "
         "again. Tell the people; clinicians and admins enroll a new second factor at the next login")


def main(argv: Sequence[str] | None = None, *, service_factory: account_batch.ServiceFactory | None = None,
         configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    return account_batch.main(COMMAND, argv, service_factory or reset_mfa.default_service_factory,
                              configure_logging=configure_logging)


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
