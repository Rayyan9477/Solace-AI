# Runbook: clinician and admin onboarding

Only an operator creates CLINICIAN and ADMIN accounts, with a command inside the user-service container (D-13). No
public route does it. Clinicians on the on-call roster get the crisis pages, so treat this as a safety procedure.

**Go-live minimum:** two on-call clinicians (a primary and a backup) who have both finished the steps below, and a
monitored fallback mailbox in `NOTIFICATION_FALLBACK_ONCALL_EMAIL`.

## 1. Create the account

```bash
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.provision_clinician \
  --email "clinician@example.org" --display-name "Dr Example" --phone "+15555550100"
```

Keep `/app/docker/entrypoint.sh` in the command: `exec` skips the entry script that loads the secrets from their files,
and without it the command stops before it creates anything.

| Flag | Meaning |
|---|---|
| `--email`, `--display-name`, `--phone` | Required. Crisis pages go to this email, so check it with the clinician first. The phone is E.164 (`+`, country code, digits only). |
| `--on-call` | Page this clinician from now on. |
| `--backup` | Only with `--on-call`: page them after the primaries. |
| `--role CLINICIAN\|ADMIN` | Default CLINICIAN. An ADMIN cannot be on call or have patients. |
| `--assign USER_ID` | Assign one existing patient to the clinician. |

Create one ADMIN first: the endpoints in step 3 need an admin login.

Output on success, and nothing else on stdout:

```
user_id=<uuid>
set_password_url=<frontend>/set-password?token=<token>
```

| Exit code | Meaning | Action |
|---|---|---|
| 0 | Created. | Go to step 2. |
| 1 | Failed; the last stderr line says why. | If the two lines were printed, only `--assign` failed: go on, and assign with step 3. If the last line names an account that may have been left behind, or says the run was interrupted, see "An interrupted run". Otherwise no account was created: fix the cause and rerun. |
| 2 | Bad arguments. | Correct them and rerun. |
| 3 | The email already has an account. | Use another address, or the endpoints in step 3 for the existing account. After an interrupted run, it can be that run's own account: see below. |

### An interrupted run

Ctrl-C removes the unfinished account and exits 1. Press it once and wait for the last line. A second Ctrl-C abandons
the removal and can leave the account behind.

- "no account was created": rerun the command.
- It names an account that may have been left behind, or says an account may exist: rerun the command. If the rerun
  exits 3, the account is there, but its link is lost. Follow "A lost or expired link", and check the on-call list in
  step 3, because that account can already be on it.
- No last line, for example because the terminal closed: the command may still be running in the container. Wait a
  minute, then do the same.

If the two result lines were printed, the account is complete.

## 2. Hand over the set-password link

- The link works **once**, for **72 hours**. Whoever holds it owns the account.
- Send it to the clinician directly, over a private channel. Never paste it into a ticket, a shared chat or a log, and
  clear it from your terminal.
- The password needs at least 8 characters, with an upper-case letter, a lower-case letter and a digit. A refused
  password does not use the link up.
- The link's page calls `POST /api/v1/users/account-setup` with `{"token": "...", "new_password": "..."}`. It
  answers 204, or 400 with the code `INVALID_TOKEN` (used, expired or unknown) or `WEAK_PASSWORD`.
- `INVALID_TOKEN` also covers an account that is suspended, deleted or no longer a clinician or admin. That does not use
  the link up: for a suspended account it works again, within its 72 hours, once the account is active.
- A 500 with the code `CHANGE_FAILED` means that the database failed. The link is used up only together with the password
  change, so ask the clinician to try the same link again. If it now answers `INVALID_TOKEN`, the first try may have
  been stored just before the connection broke: ask them to log in with the password they chose then. If that fails
  too, follow the next section.
- Ask the clinician to confirm that they can log in. Someone on call who never used the link still gets pages, but
  cannot log in.

### A lost or expired link

No command issues a second link. Create a new account with another address of the clinician. If the old one was on
call, put the new one on call before you take the old one off (step 3); until then the old one still gets pages. Tell
the engineering team about the unused account so that it can be removed.

## 3. On-call, backup and patients

Log in as an ADMIN and send the access token as `Authorization: Bearer <token>`.

| Task | Request |
|---|---|
| Put on call as a primary | `PUT /api/v1/admin/clinicians/{user_id}/on-call` `{"on_call": true, "backup": false}` |
| Put on call as a backup | the same with `{"on_call": true, "backup": true}` |
| Take off call | the same with `{"on_call": false, "backup": false}` |
| Assign a patient | `POST /api/v1/admin/assignments` `{"clinician_id": "...", "user_id": "..."}` |
| See who is on call | `GET /api/v1/users/on-call-clinicians` |

Only an ACTIVE clinician can go on call or be assigned a patient. A patient's assigned clinicians are paged; without
any, the on-call roster is, and without a roster, the fallback mailbox. After every change, read the on-call list and
check that it still names at least two people. Put the replacement on call before you take anyone off.

## 4. Second factor

From release wave W4, clinicians and admins enrol a second factor (MFA) at their first login. Before that, the password
is the only factor, so ask for a long one from a password manager.
