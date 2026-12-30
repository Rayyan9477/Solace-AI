# Auth API contract (user-service)

The sign-in contract for the web and mobile clients. The code is the contract (D-11) and this page describes it:
`services/user-service/src/api_auth.py`, `oauth.py`, `mfa.py` and `password_reset.py`. A task that adds or changes an auth route changes this page too;
`services/user-service/tests/test_mvp_217_auth_contract_doc.py` compares the two.

Base URL: `https://auth.<domain>`, locally `http://localhost:8001`. Bodies are JSON.

## Rules for a client

1. **Decide on `error.code`**, never on `error.message`. Messages can change.
2. **In staging and production neither register nor login tells whether an address is known.** Show "check your inbox" after
   every 202, and do not log in at once: the address has to be verified first.
3. **Send one refresh at a time**, and store the new refresh token before you use the new access token.
4. **If a refresh got no answer, send the same refresh token again within 30 seconds.** Later it counts as stolen.
5. **A 503 means: keep the tokens and try again later.** A 401 from refresh means: log in again.
6. **A sign-in that succeeds does not always give tokens.** Look at the body: `access_token`, `mfa_required` or
   `mfa_enrollment_required`. See "Second factor".

## Errors

Every error has this form:

```json
{"error": {"code": "INVALID_CREDENTIALS", "message": "Invalid email or password", "request_id": "3f2a9c1e-0000-4000-8000-000000000001"}}
```

These can come from any route here:

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 422 | `VALIDATION_ERROR` | The body does not fit. `error.details` lists `field`, `message` and `type`, never the value sent | Correct the input |
| 401 | `UNAUTHORIZED` | The access token is missing, expired or invalid, or its session has ended | Refresh once; if that fails, log in |
| 413 | `REQUEST_TOO_LARGE` | The body has more than 64 KB | Send a shorter body |
| 429 | `RATE_LIMIT_EXCEEDED` | Too many requests | Wait for `Retry-After` seconds |
| 429 | `TOO_MANY_OPEN_REQUESTS` | Too many requests from this address without a valid token have not sent their whole body | Wait for `Retry-After` seconds |
| 503 | `RATE_LIMIT_UNAVAILABLE` | Requests cannot be counted, so sign-in is closed. Paths under `/api/v1/auth/` and the password change only | Wait for `Retry-After` seconds |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The session store cannot be reached. Nothing was signed in or out for certain | Keep the tokens and try again |
| 503 | `HTTP_503` | The service is starting or stopping | Try again |
| 500 | `INTERNAL_ERROR` | A fault in the service | Report the `request_id` |

The two rate limit errors have no `request_id` in the body; the `X-Request-ID` header has it.

## Sessions and tokens

- A login starts a **session**. Both tokens name it in `sid`. When it ends, its access tokens stop working at once.
- An access token lives 15 minutes. `expires_in` gives its real lifetime in seconds.
- A session ends after 60 minutes without a refresh, and always **30 days** after the sign-in. A refresh does not move that
  limit.
- A refresh token works once and gives a new pair with the same `sid` and `amr`.

The times are the defaults of the service's settings.

## Token claims

Read them for display only. The service checks the tokens; a client must not decide on access by them.

| Claim | Content |
|---|---|
| `sub` | User ID (UUID). This is where a client gets it: register does not return it |
| `user_id` | The same as `sub`, for older readers |
| `email` | Address at the time of the login or refresh |
| `type` | `access` or `refresh` |
| `roles` | List of roles, for example `["user"]` |
| `role` | The same role as text, for older readers |
| `sid` | Session ID |
| `amr` | How the user signed in: `["pwd"]`, `["google"]`, `["pwd", "otp"]` or `["google", "otp"]`. `otp` is a code or a recovery code |
| `cns` | Access token only. Whether the user gave every consent that chat needs: `{"ok": true, "version": "1.0"}`. `ok` is the answer at the time of the login or refresh, `version` the current version of the documents |
| `loc` | Access token only. The locale of the profile, `ll` or `ll-CC`: `en-US` by default, `und` when it is unknown. It decides which crisis resources the user is shown |
| `mfa` | Whether a second factor was completed at this sign-in. A refresh keeps it |
| `jti` | Token ID |
| `iss` | `solace-ai` |
| `aud` | `solace-ai-api` |
| `iat` | Issued at |
| `nbf` | Not valid before |
| `exp` | Expires at |

Chat needs `cns` with `ok: true`. A token keeps the claim it was made with, so after the user gave the missing consents, refresh once and
use the new access token. When `version` is `"unknown"`, the consents could not be read and `ok` is `false`: refresh once, and if it
is still unknown, tell the user to try again later. Do not ask for the consents again because of it.

`loc` follows the profile at the next login or refresh, so refresh once after the user changed the locale. **Always send a region** when
you set it, `en-US` and not `en`: without one nobody guesses the country, and the user gets general crisis resources instead of the
numbers of their country. A token without `loc` counts as `en-US`.

A token pair is always this body:

```json
{"access_token": "<jwt>", "refresh_token": "<jwt>", "token_type": "Bearer", "expires_in": 900}
```

## Account

### The signup, screen by screen

1. Name, address and password: `POST /api/v1/auth/register`, then the verification link, then the login.
2. **The five consents that chat needs**, each a statement of its own that the person ticks: `terms_of_service`, `privacy_policy`,
   `data_processing`, `ai_companion_disclosure` (the companion is an AI and not a clinician) and `age_18_or_older` (the person is 18 or
   older). Send each with `POST /api/v1/users/me/consent`. Never tick one in advance. Whoever is not 18 cannot use the product: do not
   ask for a birth date, and do not send one; none is stored.
3. **The crisis contact, which is optional.** Ask whether a clinician may contact the person in a crisis: the consent
   `crisis_contact`. Only with it does a crisis page show the clinician the person's name, address and phone number; without it the page
   names nobody. Ask on the same screen for a phone number, also optional, and send it as `phone_e164` with
   [`PUT /api/v1/users/me`](#get-and-put-apiv1usersme). Say what it is for, and that both can be changed at any time. A phone number
   without the consent reaches nobody.
4. Refresh once: the new access token has the consents in `cns`, and chat opens.

### `POST /api/v1/auth/register`

Body: `email`, `password` (8 to 128 characters with an upper-case letter, a lower-case letter and a digit), `display_name`
(1 to 100), optional `timezone` (IANA name, default `UTC`) and `locale` (`en`, `en-US` or `en_us`, default `en-US`).

Answer: `202`, for a new address and for a known one. It does not wait for any email:

```json
{"status": "accepted"}
```

- **Staging and production give an account only to an address that the operator admitted**, with a password or with Google. Every
  other address gets the same `202`, and then neither an account nor an email. So the text after a 202 says "If this address may
  register, a link is on its way", and names a way to ask for help.
- A new address gets an email with a verification link. The owner of a known address gets a notice that they already have an
  account, at most 3 an hour. Its link opens the web app at `/login`. Nothing changes in that account.
- There is no user ID in the answer. Log in after the verification and read `sub`.
- The address is stored in lower case, an international domain in its ASCII form. Reserved domains such as `.test`, and letters
  outside ASCII before the `@`, are a 422.
- `display_name` is one line of plain text in any script: no line breaks, control characters, `<` or `>`, and no
  link: `://`, `www.`, or a host with a port, path, query or fragment. A name that shows nothing is blank. The verification
  email does not show it.

| Status | Code | Meaning |
|---|---|---|
| 422 | `VALIDATION_ERROR` | Invalid address, weak password, a name that is blank or not plain text, invalid locale or time zone |
| 503 | `REGISTRATION_UNAVAILABLE` | The account could not be stored. Try again later |

Limit: 10 a minute.

### `POST /api/v1/auth/verify-email`

Body: `{"token": "<token of the emailed link>"}`, with an optional `user_id`. The link opens the web app at
`/verify-email?user_id=...&token=...`; the app then sends this request. The older form with both values in this route's query
still works; do not build on it.

Answer: `204`. The link works once, for 24 hours.

| Status | Code | Meaning |
|---|---|---|
| 400 | `INVALID_VERIFICATION_TOKEN` | Unknown, expired or used, or the address is already verified. Offer a new link and the login |
| 503 | `VERIFICATION_UNAVAILABLE` | Could not be checked; the link still works. Try again later |

Limit: 20 a minute.

### `POST /api/v1/auth/resend-verification`

Body: `{"email": "..."}`. No login needed.

Answer: `204`, always. An unverified account gets a new link, at most 3 an hour, and older links stop working. In every other case
nothing is sent, and the answer does not tell.

Limit: 5 a minute.

### `POST /api/v1/auth/password/forgot`

For a user who forgot the password, or whose account is locked after wrong passwords. Body: `{"email": "..."}`. No login needed.

Answer: `202`, always the same, whether the address has an account or not:

```json
{"status": "accepted"}
```

An account gets an email with a link that works once, for 30 minutes. One client gets at most 3 an hour for one address, and all clients
together 10 an hour. A client is a network address, or an IPv6 network (/64). A request over these limits is mailed only while no link of the
account works, so nobody can keep the owner without a way back by asking for links: either the newest mail works, or the next request brings
one. That makes 12 mails an hour at most, unless the links are used. A mail that the mail service did not take (it could not be reached, or
turned the request down) does not count, so the next request is mailed. If the service reports a failed delivery, or gives no answer, the
mail may still arrive, so its link stays: over the limits, the next mail can then take up to 30 minutes, even if the last one never comes.
Each new link ends the older ones. The link opens the web app at `/reset-password?token=...`; the app asks for the new password and sends
the next request. Say "If this address has an account, a link is on its way. Use the newest mail", and take the token out of the address
bar (`history.replaceState`) before the page loads anything else.

Limit: 5 a minute.

### `POST /api/v1/auth/password/reset`

Body: `token` of the emailed link and `new_password` (the rules of register).

Answer: `200`. It gives no tokens, so log in next:

```json
{"status": "password_reset"}
```

- It logs out **every device** and ends every other reset link and set-password link of the account.
- It removes every link to a Google account, because somebody else may have made one. If there was one, the answer has one more field:
  `{"status": "password_reset", "google_link_removed": true}`. Then say "Google sign-in was removed. Log in with the email address of this
  account and your new password. If your Google account has the same address, you can sign in with Google again and link it with that
  password". Offer the password first: a Google account with [another address](#a-google-account-with-another-address) opens a new
  account. Without the field there was no link, and there is nothing to say.
- It verifies the address and lifts the lock after wrong passwords. A suspended account stays suspended. Somebody who goes on sending
  wrong passwords can lock it again before the user has logged in, and the login then answers `401 INVALID_CREDENTIALS` for the right
  password. So send the [login](#post-apiv1authlogin) with the new password directly after the `200`, without asking for it again. If that
  is a 401, offer a new link: another reset lifts the lock again. A user who is logged in stays logged in while the account is locked.
- It does not change the second factor: the next login asks for a code as before. There is one exception, for a user and never for a
  clinician or an administrator. A second factor that was set up before anybody had proved the mailbox may be somebody else's, so the reset
  takes it off, with its recovery codes. A proof is an earlier reset by email, or a linked Google account; the verification link alone is
  none, because the owner can open it for a registration that somebody else made. A proof counts also when the link to Google is gone, after
  this reset or a password change. The answer then has one more field:
  `{"status": "password_reset", "second_factor_removed": true}`. Say "Your second factor was removed", and offer to
  [set it up again](#second-factor) after the login: it then stays at the next reset. Without the field nothing was removed.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `INVALID_RESET_TOKEN` | The link is unknown, expired or used, or there is a newer one | Offer a new link |
| 422 | `VALIDATION_ERROR` | The new password is too weak. The link still works | Ask for another password |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | `message` tells which: the password could not be stored, or it was changed and some devices may still be logged in. It also says when Google sign-in has to be linked again, or a second factor was removed: show it | Send the same request again. If that is a 400, offer a new link: another reset logs the devices out |

Limit: 10 a minute, together with account-setup.

### `POST /api/v1/users/account-setup`

Sets the first password of an account that an operator created (clinicians, administrators). The link opens the web app at
`/set-password?token=...`; the app asks for the new password and sends this request. Body: `token` of the one-time link
and `new_password`. Answer: `204`; log in next.

| Status | Code | Meaning |
|---|---|---|
| 400 | `WEAK_PASSWORD` | The link still works |
| 400 | `INVALID_TOKEN` | The link is invalid, used or expired. The operator has to make a new one |

### `POST /api/v1/users/me/password`

Needs an access token. Body: `current_password` and `new_password` (the rules of register).

Answer: `204`. It logs out **every device, this one included**, so log in again with the new password. A reset link that was not used
yet stops working.

It also removes every link to a Google account, because somebody else may have made one. If there was one, the answer is `200` with
`{"google_link_removed": true}` instead. Then say "Google sign-in was removed. Log in with the email address of this account and your new
password. If your Google account has the same address, you can sign in with Google again and link it with that password". Offer the
password first: a Google account with [another address](#a-google-account-with-another-address) opens a new account.

The fifth wrong password within 15 minutes ends this session. Wrong passwords and codes of reauth count too. The user's other sessions go
on, and the login is not locked.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `INVALID_PASSWORD` | The current password is wrong | Ask again; do not refresh or log out |
| 400 | `CHANGE_FAILED` | The password could not be stored, or the account or its password changed in the meantime | Try again later, or log in again |
| 401 | `SESSION_REVOKED` | Too many wrong passwords. This session is ended | Log in, or offer the reset link |
| 401 | `INVALID_TOKEN` | The access token names no session (it is from an old version) | Log in |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | `message` tells which: nothing could be checked and nothing was changed, or the password was changed and some devices may still be logged in. It also says when Google sign-in has to be linked again: show it | Send the same request again |

Limit: 5 a minute.

### `DELETE /api/v1/users/me`

Deletes the account at once and logs out every device. It cannot be undone, so ask the user to confirm first.

Needs an access token and the header `X-Reauth-Token` with a token of `POST /api/v1/auth/reauth` for the purpose `account_delete`.
That token works for one request, also when the deletion then fails: get a new one before you try again.

Answer: `202`. The other services delete their data in the background; the ID names that request, for support:

```json
{"erasure_request_id": "7c1d0a52-0000-4000-8000-000000000001"}
```

Not everything goes: crisis records stay under a pseudonym that the audit trail still ties to the account, and the consents, the
audit trail and the backups stay too
([what an erased account leaves](../KNOWN-LIMITATIONS.md#28-data-and-accounts)). So the app must not promise that everything is deleted.

After a `202` delete both tokens. A device that could not be logged out loses access at its next refresh. In development the ID can
be `null`: no other service was told.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 401 | `REAUTH_REQUIRED` | The reauth token is missing, expired, used, or of another session. Nothing was deleted by this request | Reauth, then send the request again. If reauth answers `ACCOUNT_UNAVAILABLE` after a lost answer, the earlier request deleted the account |
| 403 | `REAUTH_PURPOSE_MISMATCH` | The reauth token was issued for another purpose. It is not used up | Correct the client |
| 404 | `USER_NOT_FOUND` | The account is already deleted | Log out |
| 409 | `ON_CALL` | A clinician who is on call cannot delete the account. Nothing was deleted, and the session goes on | Show `message`: ask an admin to take you off call first |
| 503 | `ERASURE_INCOMPLETE` | The deletion did not finish. The account is normally still there | Reauth and try again later. If the session has ended, log in first |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The tokens could not be checked. Nothing was deleted | Try again later |

### `GET` and `PUT` /api/v1/users/me

The profile. `PUT` changes only the fields that are sent: `display_name`, `timezone`, `locale` (the forms of register), `avatar_url`,
`bio` and `phone_e164`. Both answer `200` with the whole profile.

- `phone_e164` is optional: `+`, the country code and the number, digits only, for example `+15555550100`. An empty text removes it; in
  the answer it is then `null`. It is encrypted, goes with the account, and reaches a clinician only in a crisis page, with the consent
  `crisis_contact`.

| Status | Code | Meaning |
|---|---|---|
| 403 | `PHONE_SET_BY_OPERATOR` | The phone number of a clinician or admin is set by an operator. Nothing was changed. Show `message`: they ask an operator, who has a command for it |
| 422 | `VALIDATION_ERROR` | A field has a wrong form. Nothing was changed |

### `POST /api/v1/users/me/consent`

Records one consent or its revocation. Needs an access token. Body: `consent_type`, `granted` and `version`, the version of the document
that the user saw. Chat needs `terms_of_service`, `privacy_policy`, `data_processing`, `ai_companion_disclosure` and `age_18_or_older`,
each given for the current version. `crisis_contact` is optional: see [the signup](#the-signup-screen-by-screen).

Answer: `201` with the stored record.

- **After a grant** the tokens still say what they said before. Refresh once to get the new `cns`.
- **Revoking one of the five that chat needs** logs out **every device, this one included**. The user can log in again, but chat stays closed until the
  consent is given again.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `CONSENT_VERSION_MISMATCH` | The document has another version by now. The message names it | Show the user that version and ask again. Never repeat the grant by yourself |
| 503 | `SESSION_REVOCATION_FAILED` | The revocation was stored, but some devices may still be logged in | Send the same request again. If the repeat is a 401, log out |

## Session

### `POST /api/v1/auth/login`

Body: `email` and `password`. Answer: `200` with a token pair, or with one of the two steps of "Second factor".

| Status | Code | Meaning |
|---|---|---|
| 401 | `INVALID_CREDENTIALS` | Unknown address, wrong password, or an account that is locked, suspended or, in staging and production, not verified. The answer does not tell which. Offer to check the inbox for a verification link, and resend-verification |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | No session could be started. Try again later |

The right password of an account that is not verified yet sends it a new verification link. It counts towards the 3 an hour of
resend-verification, and older links stop working. In development such an account can log in.

Five wrong passwords lock an account for 30 minutes. Limit: 20 a minute.

### `POST /api/v1/auth/refresh`

Body: `{"refresh_token": "<jwt>"}`. Answer: `200` with a new token pair for the same session. The old refresh token is then used up.

- **Retry:** the same refresh token, sent again within 30 seconds of its first use, gives a valid pair again. This is for an answer
  that was lost on the way.
- **Reuse:** later, it counts as stolen and ends the session, also for whoever holds the new pair.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 401 | `UNAUTHORIZED` | The refresh token is expired or not a valid token | Log in |
| 401 | `SESSION_EXPIRED` | The session has ended: a logout, a password change, a revoked consent, 60 minutes without a refresh, or 30 days since the sign-in | Log in |
| 401 | `REFRESH_REUSED` | The token was used before. This session is ended; the user's other sessions go on | Log in, and tell the user |
| 401 | `ACCOUNT_UNAVAILABLE` | The account is suspended, deleted or not active. This session is ended | Log out |
| 401 | `INVALID_TOKEN` | The token names no session (it is from an old version) | Log in |
| 401 | `INVALID_TOKEN_TYPE` | An access token was sent. Nothing is ended | Correct the client |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | Could not be checked, or a session could not be ended yet | Keep the tokens and send the same request again |

Limit: 30 a minute.

### `POST /api/v1/auth/reauth`

Asks the user again before a step that a stolen access token must not reach. Needs an access token. Body: `password`, or `code` for a
user with a second factor, and `purpose`, which is `account_delete` or `sensitive` (the default). Answer: `200`:

```json
{"reauth_token": "<jwt>", "expires_in": 300}
```

Send the token in the header `X-Reauth-Token`. It is good for 300 seconds, in the same session, for that purpose only. It is no access
token.

- **Google:** an account that Google sign-in created has a password that nobody knows, until its user sets one with a reset link. When `amr` holds `google`, send the body without
  `password` within 300 seconds of the sign-in; a refresh does not count as one. Later the answer is `REAUTH_REQUIRED`: send the user
  through the Google sign-in again and use the new session.
- **Second factor:** a user who has one needs `code`, a code of the authenticator app or a recovery code. The password alone or a Google
  sign-in alone is not enough. A code works once, so the code of the login does not work here: wait for the next one, at most 30 seconds.
- **Wrong passwords and codes:** the fifth within 15 minutes ends this session, with those of `/mfa/recovery-codes` counted. The user's
  other sessions go on, and the login is not locked.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `PASSWORD_REQUIRED` | No password, and this session is not from a Google sign-in | Ask for the password |
| 400 | `MFA_CODE_REQUIRED` | The account has a second factor, and no `code` was sent. It is not counted | Ask for the code |
| 400 | `MFA_NOT_ENROLLED` | A `code` was sent, but the account has no second factor | Send the password only |
| 401 | `INVALID_CREDENTIALS` | Wrong password | Ask again; do not refresh or log out |
| 401 | `MFA_INVALID` | The code is wrong or was used already | Ask for the next code; do not refresh or log out |
| 401 | `SESSION_REVOKED` | Too many wrong passwords or codes. This session is ended | Log in |
| 401 | `REAUTH_REQUIRED` | The Google sign-in is too old | Sign in with Google again |
| 401 | `ACCOUNT_UNAVAILABLE` | The account is suspended, deleted or not active. This session is ended | Log out |
| 401 | `INVALID_TOKEN` | The access token names no session (it is from an old version) | Log in |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | Could not be checked | Try again later |

Limit: 10 a minute.

### `POST /api/v1/auth/logout`

Needs an access token. Ends the session of that token; the user's other devices stay logged in. Answer: `204`.

After a 503 `IDENTITY_BACKEND_UNAVAILABLE` the session may still be open. Send the request again. If the repeat is a 401, the session is ended.

Limit: 30 a minute, together with revoke-token.

### `POST /api/v1/auth/revoke-token`

Needs an access token in `Authorization`. Stops that one token and leaves its session open, so its refresh token still works. To log
out, use logout. Answer: `204`.

Limit: 30 a minute, together with logout.

## Second factor

A code of an authenticator app (TOTP, RFC 6238: 6 digits, 30 seconds). Clinicians and admins must have one; every other user may. A right
password, or a Google sign-in, of such an account gives no tokens and no session. `login`, `exchange` and `link` answer `200` with one
of these instead:

```json
{"mfa_required": true, "mfa_token": "<jwt>", "expires_in": 300}
```

The account has a second factor. Ask for the code and post it with the `mfa_token` to `/mfa/verify`.

```json
{"mfa_enrollment_required": true, "enrollment_token": "<jwt>", "expires_in": 600}
```

A clinician or an admin who has none yet. Send the `enrollment_token` as `Authorization: Bearer <token>` to `/mfa/enroll/start` and then to
`/mfa/enroll/confirm`, which gives the tokens.

Neither token is an access token. Both work for one sign-in, and stop working when the password changes or support resets the second
factor. Keep them in memory only.

The limit of 10 a minute is one for all four routes below, but it is not counted in the same way everywhere. `verify`, `recovery-codes`
and the enrollment with an `enrollment_token` are counted for each client address, so people behind one address share it. The enrollment
with an access token is counted for each user.

### `POST /api/v1/auth/mfa/verify`

Body: `mfa_token`, and either `code` (6 digits) or `recovery_code` (as it was shown; capitals, spaces and the dash do not matter).

Answer: `200` with a token pair whose `mfa` is `true`.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 401 | `MFA_INVALID` | The code is wrong or was used already, also at another sign-in | Ask for the next code |
| 401 | `MFA_TOKEN_INVALID` | The `mfa_token` is expired or used, had five attempts, or the account or its password changed | Log in again |
| 422 | `VALIDATION_ERROR` | Not exactly one of the two codes, or not in its form. It is not counted | Correct the input |
| 429 | `MFA_LOCKED` | Ten attempts for this account within 15 minutes, whatever the token. Recovery codes are locked too | Wait for `Retry-After` seconds at most, then log in |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | Could not be checked. The code, or the `mfa_token`, may be used up | Log in again later, with the next code |

If the answer was lost, log in again and wait for the next code. Limit: 10 a minute for each client address,
together with recovery-codes and with enroll/start and enroll/confirm when they are sent an `enrollment_token`.

### `POST /api/v1/auth/mfa/enroll/start`

Needs an `enrollment_token` or an access token in `Authorization`. An access token whose sign-in is more than 300 seconds old also needs the
header `X-Reauth-Token` with a token of `POST /api/v1/auth/reauth` for the purpose `sensitive`, which is then used up.

Answer: `200`. It is shown this once, so do not store it:

```json
{"otpauth_uri": "otpauth://totp/Solace-AI:ada%40example.com?secret=<base32>&issuer=Solace-AI", "secret": "<base32>"}
```

Show `otpauth_uri` as a QR code that the app draws itself, never through a web service, and `secret` for typing in. Nothing is on before
`confirm`. A new `start` replaces the secret of the one before.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 401 | `REAUTH_REQUIRED` | The sign-in is too old, and `X-Reauth-Token` is missing, used, expired or for another purpose | Reauth for `sensitive`, then send the request again |
| 401 | `MFA_TOKEN_INVALID` | The `enrollment_token` is expired or used, or the account or its password changed | Log in again |
| 401 | `ACCOUNT_UNAVAILABLE` | The account is suspended, deleted or not active | Log out |
| 401 | `INVALID_TOKEN` | The access token names no session (it is from an old version) | Log in |
| 409 | `MFA_ALREADY_ENROLLED` | The account has a second factor. It cannot be replaced here | Offer support, or `/mfa/recovery-codes` for new recovery codes |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | Could not be stored or checked | Try again later |

Limit: 10 a minute. With an access token it is counted for each user, together with confirm. With an `enrollment_token` it is counted
for each client address, together with confirm, verify and recovery-codes.

### `POST /api/v1/auth/mfa/enroll/confirm`

Needs the same token as `start`. Body: `{"code": "<the first code of the app>"}`.

Answer: `200`. The second factor is on from now on:

```json
{"recovery_codes": ["<xxxxx-xxxxx>", "..."]}
```

- **Show the ten recovery codes at once and ask the user to keep them.** They are shown this once, and nobody can show them again. Each works
  once instead of a code. `/mfa/recovery-codes` makes new ones. A user who loses the phone and the codes needs support.
- With an `enrollment_token` the answer also has `access_token`, `refresh_token`, `token_type` and `expires_in`. If they are missing, no
  session could be started: show the recovery codes all the same, then log in with the next code.
- With an access token the session goes on as it is, with `mfa` still `false`.
- **Every other session of the user ends**, on every device: it was opened without the second factor. Those devices log in again, with a code.
- `"other_sessions_ended": false` is there only when that failed, and some may go on. Tell the user, and offer the password change, which
  ends every session.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 401 | `MFA_INVALID` | The code is wrong, or no `start` came before. The factor stays off | Ask for the next code, or start again |
| 401 | `MFA_TOKEN_INVALID` | The `enrollment_token` is expired or used, had five attempts, or the account or its password changed | Log in again |
| 409 | `MFA_ALREADY_ENROLLED` | The account has a second factor | Log in with a code |
| 429 | `MFA_LOCKED` | Five attempts in this session within 15 minutes | Wait for `Retry-After` seconds at most |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | Could not be checked or stored. The factor may be on, and then every other session has ended if that was possible | Send it again later, or with an `enrollment_token` log in again. A `409`, or a login that asks for a code, says that the factor is on: offer the password change, which ends every session. Nobody can show its recovery codes: make new ones with `/mfa/recovery-codes` |

Limit: 10 a minute. With an access token it is counted for each user, together with start. With an `enrollment_token` it is counted
for each client address, together with start, verify and recovery-codes.

### `POST /api/v1/auth/mfa/recovery-codes`

Makes ten new recovery codes: for a user who has used most of them, lost them, or never saw them because the answer of `confirm` was
lost. Needs an access token **and** a code. Body: `{"code": "<a code of the app, or a recovery code>"}`. The session alone is never
enough, and neither is a reauth token.

Answer: `200`. It is shown this once, so do not store it:

```json
{"recovery_codes": ["<xxxxx-xxxxx>", "..."]}
```

- **The old ones stop working at once**, all of them, together with the code that was sent. Say so before the user confirms, and ask
  them to keep the new ones and throw the old ones away.
- Nothing else changes: the app goes on as it is, and so does every session.
- Send the request once. If two calls were both accepted, only the later set works, and the earlier call is answered with a `409`.
- **Wrong codes:** the fifth within 15 minutes ends this session, with the wrong codes and passwords of reauth and of the password change
  counted. The user's other sessions go on, and the login is not locked.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `MFA_NOT_ENROLLED` | The account has no second factor. It is not counted | Offer the enrollment |
| 401 | `MFA_INVALID` | The code is wrong or was used already, also at the login | Ask for the next code; do not refresh or log out |
| 401 | `SESSION_REVOKED` | Too many wrong passwords or codes. This session is ended | Log in |
| 401 | `ACCOUNT_UNAVAILABLE` | The account is suspended, deleted or not active | Log out |
| 401 | `INVALID_TOKEN` | The access token names no session (it is from an old version) | Log in |
| 409 | `RECOVERY_CODES_REPLACED` | Another call made newer codes in the meantime, perhaps on another device | Use those. If the user knows of no other call, offer the password change, then make new codes |
| 429 | `MFA_LOCKED` | Five attempts in this session within 15 minutes, and not all of them could be checked, or the session could not be ended | Wait for `Retry-After` seconds at most |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | Could not be checked or stored. The old codes may be gone | Send it again later, with the next code of the app. If a recovery code was sent and the repeat is a `401`, the old codes are gone: only a code of the app helps now |

A user who has neither the app nor a recovery code cannot do this: support resets the second factor
(`docs/runbooks/clinician-onboarding.md`, "A lost second factor").

Limit: 10 a minute for each client address, whoever is signed in, together with verify and with enroll/start and enroll/confirm when
they are sent an `enrollment_token`.

## Google sign-in

All four routes are a 404 `NOT_FOUND` unless the operator configured Google. The steps:

1. Open `/start` in the browser, as a page and not with `fetch`, with the address in your app to come back to.
2. The user signs in at Google, which sends the browser to `/callback`, and that sends it to your address with `?code=...` or
   `?error=...`. No token is ever in a URL.
3. Your page posts the code to `/exchange` within 60 seconds and gets the token pair.

A Google account belongs to one account here by Google's own ID for it, never by its address. When an account with the same address
exists and is not linked yet, step 2 ends with `?error=account_link_required&link_code=...` instead: ask for that account's password and
post both to `/link`, which answers with the token pair. This is needed once, and again after a new password; later sign-ins get a `code`.
After a new password it works only for a Google account with the same address, not for one with
[another address](#a-google-account-with-another-address).

**Check in step 3 that your app started this sign-in.** Otherwise somebody can send a user a link with the code of a foreign account,
and the user then writes in that account. Put a random value of your own in the query of `redirect_uri`, for example
`https://app.example/auth/done?attempt=<random>`, keep it in `sessionStorage`, and post the code only if the two are equal. Then remove
the query from the address bar (`history.replaceState`). Do the same before you ask for a password for a `link_code`: otherwise a user
could be led to link somebody else's Google account to their own account.

### `GET /api/v1/auth/oauth/google/start`

Query: `redirect_uri`, URL-encoded. Answer: `302` to Google.

- Its origin (scheme, host and port) must be on the operator's list; the path is yours to choose. Only `https` and `http` addresses work, so
  a mobile app needs an https app link: another app on the phone could claim a scheme such as `myapp://` and receive the code.
- An address with a fragment (`#`), a user name, a backslash, a `*` or a space is refused. Your own query is kept, except for
  parameters named `code`, `error` or `link_code`.
- The answer sets the cookie `solace_oauth_state` (HttpOnly, SameSite=Lax, 10 minutes, and Secure when the callback is https). It ties the
  sign-in to this browser, so start and callback have to run in the same one.

| Status | Code | Meaning |
|---|---|---|
| 400 | `REDIRECT_URI_NOT_ALLOWED` | `redirect_uri` is missing or not on the list. Correct the client or the operator's list |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The sign-in could not be started. Try again later |

Limit: 30 a minute, together with callback, exchange and link.

### `GET /api/v1/auth/oauth/google/callback`

Google sends the browser here; an app never calls it. It finds the account that is linked to the Google account, or creates one on the
first sign-in, already verified and linked. An account that only has the same address is not changed. Answer: `302` to your
`redirect_uri` with one of these added:

| Parameter | Meaning | What to do |
|---|---|---|
| `code` | The one-time code | Post it to `/exchange` within 60 seconds |
| `error` = `account_link_required`, with `link_code` | An account with this address exists and is not linked to this Google account. Its state is not told | Ask for the account's password and post it with the code to `/link` within 5 minutes |
| `error` = `email_not_verified` | Google has not verified the address of the Google account | Tell the user to verify it at Google, or to register with a password |
| `error` = `account_unavailable` | The linked account is suspended, locked or deleted, or there is no account yet and the operator has not admitted this address | Offer support |
| `error` = `oauth_failed` | The user cancelled, Google or this service did not answer as expected, or no account could be created from the Google identity | Start again once; if it ends the same way, do not retry, and offer registration with another address or support |

Without a valid sign-in there is no address to go back to, so these two are JSON and no redirect:

| Status | Code | Meaning |
|---|---|---|
| 400 | `OAUTH_STATE_MISMATCH` | The sign-in is unknown, used or older than 10 minutes, or was started in another browser. Start again. With two tabs open at once, only the one that started last can finish |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The sign-in could not be checked. Start again later |

Limit: 30 a minute, together with start, exchange and link.

### `POST /api/v1/auth/oauth/google/exchange`

Body: `{"code": "<code of the redirect>"}`. Answer: `200` with a token pair whose `amr` is `["google"]`, or with one of the two steps of
"Second factor". The code works once, whatever the answer is.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `INVALID_CODE` | The code is unknown, used or older than 60 seconds | Start the sign-in again |
| 401 | `ACCOUNT_UNAVAILABLE` | The account was suspended, locked or deleted in the meantime, or it is not linked to this Google account any more | Start the sign-in again once; if it ends the same way, offer support |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | No session could be started, and the code may be used up | Start the sign-in again later |

Limit: 30 a minute, together with start, callback and link.

### `POST /api/v1/auth/oauth/google/link`

Links the Google account to the account with the same address, once its password proves whose it is. Body:
`{"link_code": "<link_code of the redirect>", "password": "<the account's password>"}`. Answer: `200` with a token pair whose `amr` is
`["google"]`, or with one of the two steps of "Second factor"; the link is stored then all the same. An account that was not verified yet is
verified with it: Google has proved the address.

The code works once, whatever the answer is, and for 5 minutes. After a wrong password start the Google sign-in again to get a new one. Only
a 422 does not use it up.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `INVALID_CODE` | The code is unknown, used, older than 5 minutes, or a `code` for `/exchange`. Or the password was right, and it is newer than the code | Start the sign-in again |
| 401 | `INVALID_CREDENTIALS` | Wrong password, or an account that is locked, suspended or deleted. The answer does not tell which | Start the sign-in again and ask again, or offer support |
| 409 | `OAUTH_SUBJECT_LINKED` | The Google account was linked to another account in the meantime. Nothing was linked | Start the sign-in again; it opens that account |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | No session could be started. The Google account may be linked already | Start the sign-in again later |

A wrong password counts like one at login: five lock the account for 30 minutes.

The password of an account that somebody else registered with the user's address is unknown to the user. Offer `/auth/password/forgot`: the
mail goes to the user, the reset ends the other person's access and a second factor that the other person set up, and the new password then
links the Google account.

A new password ends every link of the account to a Google account, and every `code` and `link_code` from before it: after
`/auth/password/reset` and after `/users/me/password`. So does an operator who resets the credentials of an account (a lost second factor,
or an account that somebody else had). The next Google sign-in then ends with `account_link_required` again, if the address of the Google
account is still the address of the account here. If not, see [below](#a-google-account-with-another-address).

Limit: 30 a minute, together with start, callback and exchange.

### A Google account with another address

A linked Google account keeps opening its account when its address at Google changes, because Google's own ID decides. Once a new password
or an operator has ended the link, only the address leads to the account. A Google account with another address then gets no
`account_link_required`: the sign-in makes a new, empty account and answers with a `code` like any other. The Google account belongs to
that new account from then on, and no route links it to the old one. The old account and its history are still there: the user logs in with
the email address of the account and the new password. So offer that login first after `google_link_removed`, and to a user who finds their
account empty after a Google sign-in.

### Settings of the operator

| Variable of user-service | Content |
|---|---|
| `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET` | The OAuth client at Google. Google sign-in is off unless both are set |
| `GOOGLE_OAUTH_REDIRECT_URI` | The callback above, exactly as registered at Google: `https://auth.<domain>/api/v1/auth/oauth/google/callback` |
| `OAUTH_ALLOWED_REDIRECT_ORIGINS` | The origins that `redirect_uri` may name, separated by commas, for example `https://app.example`. No paths and no `*` |
| `GOOGLE_OAUTH_ISSUER`, `GOOGLE_OAUTH_AUTHORIZE_URL`, `GOOGLE_OAUTH_TOKEN_URL`, `GOOGLE_OAUTH_JWKS_URL` | Google's own when blank. A test stack points them at its stub |

With Google sign-in on, staging and production do not start without the second and the third row. Development falls back to
`http://localhost:8001/api/v1/auth/oauth/google/callback` and `http://localhost:3000`.

## Keys

### `GET /.well-known/jwks.json`

Answer: `200` with the public keys that check the tokens, each under its `kid`: the key that signs now and, during a rotation, the
one before it. Staging and production always sign with RS256. `{"keys": []}` means a development environment that signs with a shared
secret.
