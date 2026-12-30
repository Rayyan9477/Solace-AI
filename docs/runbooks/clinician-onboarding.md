# Runbook: clinician and admin onboarding, and who may register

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

**Ctrl-C does not stop this command.** It ends only `docker compose exec` on the host: the command goes on in the container, to its
end, and what it prints is lost, the link too. So read the address before you press Enter, and wait for the last line. After Ctrl-C there
is no last line: do what the third point says.

- "no account was created": rerun the command.
- It names an account that may have been left behind, or says an account may exist: rerun the command. If the rerun
  exits 3, the account is there, but its link is lost. Follow "A lost or expired link", and check the on-call list in
  step 3, because that account can already be on it.
- No last line, because of Ctrl-C or because the terminal closed: wait a minute, because the command is still running in the
  container, and then rerun it as above. **Was the address or the name wrong?** Then do not only correct it: the account with the wrong
  address exists by now, and with `--on-call` crisis pages go there. Look for it in the on-call list and take it off (step 3).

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
- Ask the clinician to confirm that they can log in; the first login sets up the second factor (step 4). Someone on call who never used the link still gets pages, but
  cannot log in.

### A lost or expired link

The clinician can ask for a new link themselves: "Forgot password" in the app, or
`POST /api/v1/auth/password/forgot` with `{"email": "<the address of the account>"}`. It mails a link that works once, for
30 minutes, and sets the first password as well. The answer is the same for every address, so if no mail comes, check the
address with the clinician and look in the spam folder. After three requests within an hour the next mail comes only when the
last link has died, 30 minutes after it was sent at most: use the newest mail until then.

If the login refuses the new password right after a reset, somebody may be sending wrong passwords for that address: five of them
lock the account for 30 minutes. The clinician resets again and logs in at once
([known limits](../KNOWN-LIMITATIONS.md#28-data-and-accounts)).

Only if that mailbox cannot be reached any more, or the address was wrong, the clinician needs a new account with another address.
Prove who is asking first, with the checks 1 to 3 of [a lost second factor](#a-lost-second-factor): the new account gets their pages
and patients. Then create a new account (step 1), without delay for a wrong address: crisis pages go to it. If the old account was
on call, put the new one on call before you take the old one off (step 3); until then the old one still gets pages. Tell the
engineering team about the unused account so that it can be removed.

## 3. On-call, backup and patients

Log in as an ADMIN with the second factor (step 4) and send the access token as `Authorization: Bearer <token>`. A token
without a second factor gets a 403 with the code `MFA_REQUIRED`: log out, log in again and give the code of the
authenticator app. If the admin cannot do that, crisis pages still go out to the people who are on call now.

| Task | Request |
|---|---|
| Put on call as a primary | `PUT /api/v1/admin/clinicians/{user_id}/on-call` `{"on_call": true, "backup": false}` |
| Put on call as a backup | the same with `{"on_call": true, "backup": true}` |
| Take off call | the same with `{"on_call": false, "backup": false}` |
| Assign a patient | `POST /api/v1/admin/assignments` `{"clinician_id": "...", "user_id": "..."}` |
| End an assignment | `DELETE /api/v1/admin/assignments?clinician_id=...&user_id=...` |
| See the patients of a clinician | `GET /api/v1/admin/assignments?clinician_id=...` |
| See the clinicians of a patient | `GET /api/v1/admin/assignments?user_id=...` |
| See who is on call | `GET /api/v1/users/on-call-clinicians` |

Only an ACTIVE clinician can go on call or be assigned a patient. A patient's assigned clinicians are paged; without
any, the on-call roster is, and without a roster, the fallback mailbox. After every change, read the on-call list and
check that it still names at least one with `"backup": false` and one with `"backup": true`: the first is paged at once, the second when
nobody answers. Without a backup the later pages go to the fallback mailbox alone. Put the replacement on call before you take anyone off.

- **An answer with a `warning` instead of a plain 204** means that the change is made and that it took the last primary off call
  (`NO_PRIMARY_ON_CALL`), or that the list could not be read (`ON_CALL_COVER_UNKNOWN`). Put a primary on call at once. The alert
  [NoPrimaryOnCall](alerting.md#noprimaryoncall) says the same after 2 minutes.
- **The end of an assignment counts at once:** the clinician's next request for the patient's data gets a 403, and the next crisis
  page goes to the patient's other clinicians or to those on call. One thing stays: a clinician who acknowledged a crisis of the
  patient in the last 72 hours still reaches the record for the rest of that time. A 404 with `ASSIGNMENT_NOT_FOUND` means that there
  is no such assignment.
- The lists have ids and dates only, 50 on a page. `limit` (100 at most) and `offset` turn the page while `has_more` is `true`.

### A clinician who leaves

1. Put the replacement on call, then take the clinician off call.
2. List their patients, assign each one to somebody else first, and then end the old assignment. A patient without an assigned
   clinician is covered by the people on call.
3. The clinician deletes the account in the app. That is refused with `ON_CALL` while they are on call. If they cannot do it any more,
   take the account over as [`compromised`](#a-lost-second-factor): that ends every session and makes the password unusable. No command
   suspends an account.

### A clinician with a new phone number

The app refuses the change with 403 and `PHONE_SET_BY_OPERATOR`: whoever got into a session could otherwise move the number. An
operator changes it with the command below. Until then pages still arrive, because they are emails, but the extra SMS (only with
`SMS_ENABLED=true`) goes to the old number, so do it the same day.

The clinic's own records need the new number too, because you call back on it before you reset
[a lost second factor](#a-lost-second-factor). That makes this request worth as much as a reset to somebody who has the password:

1. **Prove who is asking** before you write anything down. Call back on the old number, never on the new one or on a number from the request.
   If the old number is not theirs any more, see them in person. In both cases a **second person** confirms it, as in point 3 of the reset.
2. Only then write the new number into the records, with the date and who confirmed it, and strike the old one. From then on neither the old
   number nor the number of the onboarding is good for a call back.
3. Change it in the account. Take `USER_ID` from `GET /api/v1/users/on-call-clinicians`, which lists name, id and number, or from the
   record of the onboarding, and compare the name there: the command prints no name. Without `--confirm` it changes nothing and shows
   `role` and `on_call`: read them, then run it again with `--confirm`.

   ```bash
   docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.provision_clinician set-phone \
     --user-id "<USER_ID>" --phone "+15555550100" --operator "<your operator name>"
   ```

   `result=changed` means that the next page uses the new number. Exit 1 says on the last line of stderr whether the number may be changed: run
   it again, which does no harm. Exit 2 means a bad argument, or an id that is no clinician or admin: a patient sets their own number in
   the app. The audit trail holds your operator name and the account, never the number.
4. If the proof in point 1 fails, write nothing down, do not run the command and keep the old number. Somebody may have the password: ask
   the clinician, in person, to set a new one.

After a restore the account has the number of the restored time: run the command again for each number that the clinic's records show as newer.

## 4. Second factor

Clinicians and admins set up a second factor (MFA) at their first login. The login gives them no access before that: the app
shows a QR code for an authenticator app on their phone, asks for the first code, and then shows ten recovery codes.

- Ask them to do it in the same hour, with you on the line. Until then the password alone opens the account to whoever has it first.
- **The ten recovery codes are shown once.** Ask them to keep the codes in a password manager or on paper, not on the same phone.
  Each code replaces the app once.
- An account from before this rule is asked at its next login. Its open sessions lose access to staff pages, and end when the
  second factor is set up; log in again.
- Ten wrong codes within 15 minutes lock the second factor of the account for the rest of that time.

### A lost second factor

**Lost only the codes, or never saw them?** Nobody has to reset anything. Logged in, the clinician makes ten new ones in the
app with a code of the authenticator app (`POST /api/v1/auth/mfa/recovery-codes`). The old ones stop working.

**Lost the phone, but has a recovery code?** It logs them in. It does not move the authenticator to a new phone, so they need
the reset below as well.

**Lost both?** They cannot log in. Pages still reach them, and the acknowledgement link in a page works without a login. If
they are on call, put somebody else on call first (step 3).

A reset leaves the account with its password alone until the new second factor is set up, and whoever asks for one may be an
attacker who has that password. So **prove who is asking**, each time, also when you know the voice or are in a hurry:

1. Hang up, or do not answer the message. Call back on a phone number that was **already on file** before the request: the
   one that the clinic's own records have, or the number of the account's onboarding, but that one only while no newer one was written
   down. **Never** use a number, a link or an address from the request itself, a number that is struck, or one that was
   written down in the last 14 days: then see them in person instead of the call.
2. On that call, ask them to confirm the request, what was lost, and when.
3. A **second person**, who is not the one asking and not you, confirms it: a supervisor of the clinician, or another operator
   who makes the same call. Write down who it was, and when, in the access record of your organisation. The audit trail holds
   only your operator name, the reason and the account.
4. If any of this fails, do not reset. If you think that somebody else has the phone or the password, the reason is
   `compromised`. If they may have the mailbox as well, read "What the clinician does next", point 1, before you run anything.

**Is somebody else in play? The new password comes before the reset.** When somebody else may have the password, ask the
clinician to set a new one at once, with "Forgot password", also while you still make the checks above. It needs no second
factor, ends every session, and leaves the second factor on, so the old password opens nothing from then on. Only then, before
anybody logs in, run the command with the reason `compromised`. The other way round, the reset would take off the one thing that
kept that person out. The command guards against it: with `compromised` it makes the password unusable too, in the same step.

**The command.** Without `--confirm` it changes nothing: it shows the account and what it would do. Read `user_id`, `role`,
`status` and `on_call`, then run it again with `--confirm`.

```bash
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.reset_mfa \
  --email "clinician@example.org" --reason lost_device --operator jane.doe
```

| Flag | Meaning |
|---|---|
| `--user-id UUID` or `--email` | The account. |
| `--reason` | `lost_device`: the phone is gone, and the codes too. `lost_codes`: only the codes are gone, and the app cannot be used either. `compromised`: somebody else may have the phone, the codes, the password or a session. |
| `--operator` | Your operator name: letters, digits, dot, dash, underscore. No address. It goes into the audit trail. |
| `--confirm` | Do it. |

It writes a first audit row, ends every session of the account on every device, uses up the open password reset links and
the set-password link of step 1, ends every sign-in that has begun (somebody who passed the password step before the reset
has to give it again), deletes the second factor with its recovery codes, and writes a last audit row. Without the audit
trail or the session store it deletes nothing. With `compromised` it also makes the password unusable, whichever one it is: only a new link of
"Forgot password" opens the account then. For the other reasons the password stays as it is.

In the same step it removes every link to a Google account, whatever the reason. Somebody who had the password for a moment may
have linked a Google account of their own: that asks for no second factor, and with the second factor gone it would open the
account. The dry run says how many links there are, never which. (A new password that the person sets, in the app or with "Forgot
password", removes every link too, and the audit row of that counts them in the same way.) The person can link their own Google
account again: they sign in with Google, and the app asks for the password of the account. Whoever only ever used Google has no
password yet, and sets one with "Forgot password" first. This works only while the Google account has the address of the account here:
a Google account with another address opens a new, empty account. Tell the person to log in with the address of the account and the
password then, not with Google.

**One exception:** an account without a second factor. `lost_device` and `lost_codes` change nothing there (`nothing_to_do`), so the
links stay too, and each still opens the account. The last line says how many there are. If somebody else may have been in the account,
use `compromised`: it removes them.

The audit rows count the links (`stores: oauth_accounts=<n>`):

| Row | `stores` | Meaning |
|---|---|---|
| first, `partial` | `oauth_accounts=<n>` | So many links were there when the command began. Without it there was none. |
| last, `success` or `error` | `oauth_accounts=<n>` | So many were removed. Without it none was. |
| last, `error` | `oauth_accounts`, no number | The deletion had no answer: the links may be gone. A repeat then finds none, so take the number of the first row of this run. |

| Exit code | Meaning | Action |
|---|---|---|
| 0 | Done. `result=` on stdout says what: `dry_run`, `reset`, `sessions_ended` (`compromised`, and there was no second factor) or `nothing_to_do` (no second factor; the sessions and the links to Google accounts go on). | After `reset` or `sessions_ended`, go on below. |
| 1 | `failed`, or interrupted. Or `reset` or `sessions_ended`: it is done, but the last audit row is missing. | The last line of stderr says how far it came and what is left to do. Follow it; the command can be repeated. After `reset` or `sessions_ended` report the missing row to the engineering team, and **stay on the call**: "What the clinician does next" applies as after exit code 0. |
| 2 | Bad arguments. | Correct them and rerun. |
| 3 | No such account. | Check the address with the clinician. |

**Do all the checks before `--confirm`: a reset cannot be called back.** Ctrl-C does not stop it. It ends only `docker compose exec` on
the host, the reset goes on in the container to its end, and what it prints is lost. If you pressed it, or the terminal closed, wait a
minute and run the command again without `--confirm`: `second_factor` says `no` when the reset is done. Then stay on the call and go on
below, also when the reset was a mistake: until a new second factor is set up, the password alone opens the account. If somebody else may
have the password, run it with `--reason compromised --confirm`. With `yes` it was not done, so begin again with the checks.

**What the clinician does next,** while you are still on that call:

1. For `compromised`: set a password with a new link of "Forgot password", also when they set one before the reset. The reset made it
   unusable, and it ended the links that were out: those of "Forgot password" and the set-password link of a new account. If the
   mailbox may be in other hands too, do not reset: whoever has it could set the password and then the second factor. Take the
   account off call, create a new one with another address (step 1), and tell the engineering team at once to close the old one.
2. Log in with the password. The app asks at once for a new second factor, as in step 4. Until this is done the password
   alone opens the account to whoever has it first, so do not hang up before.
3. Keep the ten new recovery codes, not on the phone, and throw the old ones away.
4. Confirm that they can see their patients, and put them on call again if you took them off.

A patient who lost their second factor gets the same checks and the same command. Call back on the number in the clinic's own records,
never on the number in the patient's account: whoever is logged in can change that one. They then log in with the password alone,
and can set a new second factor up in the app. Often "Forgot password" is enough and needs no operator: the first reset by email
takes the second factor of a patient off, and the app says so. That of a clinician or an admin stays.

## 5. Admit the people of the pilot

Staging and production run with `REGISTRATION_ADMISSION=list` and refuse to start with `open`: only an address that an operator
admitted gets an account, with a password or with Google. Everybody else gets the same answer as before, and no account and no mail.
Admit nobody from a country without verified crisis resources
([known limitations](../KNOWN-LIMITATIONS.md)). Clinicians and admins need no admission; step 1 makes their accounts.

**Addresses never go on the command line.** Write them into a file, one on each line, that only you can read, or paste them into
stdin and end with Ctrl-D. Keep the file outside the repository and off the host: the list in the database has no addresses, so
your file is the only place that says who is who.

```bash
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.admissions admit --addresses - --operator jane.doe < pilot.txt
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.admissions list
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.admissions withdraw --number 12 --operator jane.doe
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.admissions withdraw --addresses - --operator jane.doe < gone.txt
```

- `admit` prints for each `line` of your file its `number`. Write the numbers into your file. Running it again with the same file
  changes nothing and prints the numbers again.
- `list` shows each `number`, when and by whom it was admitted, and whether the address has an account.
- **`withdraw` does not close an account.** It only stops a registration that has not happened yet. A line with `account=exists` says
  that the person goes on. To close the account they delete it in the app; the operator's command `scripts.erase_accounts --user-id`
  erases it for good. An address that is `not_on_the_list` shows its account too, a number does not: use the file of
  addresses to ask again.
- Somebody who registers while you withdraw the address either has the account by then, and the line says `account=exists`, or is
  refused.
- Whoever deletes their account is off the list too, and has to be admitted again before they can come back.
- One line that is no address stops the whole run, and nothing is changed. Every change is in the audit trail with your operator name
  and the number.
- Google: admit the address of the Google account that the person will use.

| Exit code | Meaning | Action |
|---|---|---|
| 0 | Done, or nothing to do. | Read `result`: `admitted`, `already_admitted`, `withdrawn` or `not_on_the_list`. |
| 1 | Failed or interrupted; the last stderr line says why. | The lines that were printed are done. Run it again. |
| 2 | Bad arguments, or a line that is no address. | Correct it and rerun. |

**A person says that no mail came.** They got the same answer as everybody. Compare the address with your file, letter by letter, and
admit the right one; then they register again.
