# Auth API contract (user-service)

The sign-in contract for the web and mobile clients. The code is the contract (D-11) and this page describes it:
`services/user-service/src/api_auth.py` and `oauth.py`. A task that adds or changes an auth route changes this page too;
`services/user-service/tests/test_mvp_217_auth_contract_doc.py` compares the two.

Base URL: `https://auth.<domain>`, locally `http://localhost:8001`. Bodies are JSON.

## Rules for a client

1. **Decide on `error.code`**, never on `error.message`. Messages can change.
2. **In staging and production neither register nor login tells whether an address is known.** Show "check your inbox" after
   every 202, and do not log in at once: the address has to be verified first.
3. **Send one refresh at a time**, and store the new refresh token before you use the new access token.
4. **If a refresh got no answer, send the same refresh token again within 30 seconds.** Later it counts as stolen.
5. **A 503 means: keep the tokens and try again later.** A 401 from refresh means: log in again.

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
| 429 | `RATE_LIMIT_EXCEEDED` | Too many requests | Wait for `Retry-After` seconds |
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
| `amr` | How the user signed in: `["pwd"]` or `["google"]` |
| `cns` | Access token only. Whether the user gave every consent that chat needs: `{"ok": true, "version": "1.0"}`. `ok` is the answer at the time of the login or refresh, `version` the current version of the documents |
| `loc` | Access token only. The locale of the profile, `ll` or `ll-CC`: `en-US` by default, `und` when it is unknown. It decides which crisis resources the user is shown |
| `mfa` | Whether a second factor was completed. Always `false` until MFA exists |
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

### `POST /api/v1/auth/register`

Body: `email`, `password` (8 to 128 characters with an upper-case letter, a lower-case letter and a digit), `display_name`
(1 to 100), optional `timezone` (IANA name, default `UTC`) and `locale` (`en`, `en-US` or `en_us`, default `en-US`).

Answer: `202`, for a new address and for a known one. It does not wait for any email:

```json
{"status": "accepted"}
```

- A new address gets an email with a verification link. The owner of a known address gets a notice that they already have an
  account, at most 3 an hour. Nothing changes in that account.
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

### `POST /api/v1/users/account-setup`

Sets the first password of an account that an operator created (clinicians, administrators). Body: `token` of the one-time link
and `new_password`. Answer: `204`; log in next.

| Status | Code | Meaning |
|---|---|---|
| 400 | `WEAK_PASSWORD` | The link still works |
| 400 | `INVALID_TOKEN` | The link is invalid, used or expired. The operator has to make a new one |

### `POST /api/v1/users/me/password`

Needs an access token. Body: `current_password` and `new_password` (the rules of register).

Answer: `204`. It logs out **every device, this one included**, so log in again with the new password.

| Status | Code | Meaning |
|---|---|---|
| 400 | `BAD_REQUEST` | The current password is wrong, or the password could not be changed |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The password was changed, but some devices may still be logged in. Send the same request again |

Limit: 5 a minute.

### `DELETE /api/v1/users/me`

Deletes the account at once and logs out every device. It cannot be undone, so ask the user to confirm first.

Needs an access token and the header `X-Reauth-Token` with a token of `POST /api/v1/auth/reauth` for the purpose `account_delete`.
That token works for one request, also when the deletion then fails: get a new one before you try again.

Answer: `202`. The other services delete their data in the background; the ID names that request, for support:

```json
{"erasure_request_id": "7c1d0a52-0000-4000-8000-000000000001"}
```

After a `202` delete both tokens. A device that could not be logged out loses access at its next refresh. In development the ID can
be `null`: no other service was told.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 401 | `REAUTH_REQUIRED` | The reauth token is missing, expired, used, or of another session. Nothing was deleted by this request | Reauth, then send the request again. If reauth answers `ACCOUNT_UNAVAILABLE` after a lost answer, the earlier request deleted the account |
| 403 | `REAUTH_PURPOSE_MISMATCH` | The reauth token was issued for another purpose. It is not used up | Correct the client |
| 404 | `USER_NOT_FOUND` | The account is already deleted | Log out |
| 503 | `ERASURE_INCOMPLETE` | The deletion did not finish. The account is normally still there | Reauth and try again later. If the session has ended, log in first |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The tokens could not be checked. Nothing was deleted | Try again later |

The profile itself is `GET` and `PUT /api/v1/users/me`. `PUT` takes the same `locale` forms as register.

### `POST /api/v1/users/me/consent`

Records one consent or its revocation. Needs an access token. Body: `consent_type`, `granted` and `version`, the version of the document
that the user saw. Chat needs `terms_of_service`, `privacy_policy`, `data_processing` and `ai_companion_disclosure`, each given for the
current version.

Answer: `201` with the stored record.

- **After a grant** the tokens still say what they said before. Refresh once to get the new `cns`.
- **Revoking one of these four** logs out **every device, this one included**. The user can log in again, but chat stays closed until the
  consent is given again.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `CONSENT_VERSION_MISMATCH` | The document has another version by now. The message names it | Show the user that version and ask again. Never repeat the grant by yourself |
| 503 | `SESSION_REVOCATION_FAILED` | The revocation was stored, but some devices may still be logged in | Send the same request again. If the repeat is a 401, log out |

## Session

### `POST /api/v1/auth/login`

Body: `email` and `password`. Answer: `200` with a token pair.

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

Asks the user again before a step that a stolen access token must not reach. Needs an access token. Body: `password` and `purpose`,
which is `account_delete` or `sensitive` (the default). Answer: `200`:

```json
{"reauth_token": "<jwt>", "expires_in": 300}
```

Send the token in the header `X-Reauth-Token`. It is good for 300 seconds, in the same session, for that purpose only. It is no access
token.

- **Google:** an account that Google sign-in created has a password that nobody knows. When `amr` holds `google`, send the body without
  `password` within 300 seconds of the sign-in; a refresh does not count as one. Later the answer is `REAUTH_REQUIRED`: send the user
  through the Google sign-in again and use the new session.
- **Wrong passwords:** the fifth within 15 minutes ends this session. The user's other sessions go on, and the login is not locked.
- `code` is for a second factor, which does not exist yet.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `PASSWORD_REQUIRED` | No password, and this session is not from a Google sign-in | Ask for the password |
| 400 | `MFA_NOT_ENROLLED` | A `code` was sent, but the account has no second factor | Send the password only |
| 401 | `INVALID_CREDENTIALS` | Wrong password | Ask again; do not refresh or log out |
| 401 | `SESSION_REVOKED` | Too many wrong passwords. This session is ended | Log in |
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

## Google sign-in

All four routes are a 404 `NOT_FOUND` unless the operator configured Google. The steps:

1. Open `/start` in the browser, as a page and not with `fetch`, with the address in your app to come back to.
2. The user signs in at Google, which sends the browser to `/callback`, and that sends it to your address with `?code=...` or
   `?error=...`. No token is ever in a URL.
3. Your page posts the code to `/exchange` within 60 seconds and gets the token pair.

A Google account belongs to one account here by Google's own ID for it, never by its address. When an account with the same address
exists and is not linked yet, step 2 ends with `?error=account_link_required&link_code=...` instead: ask for that account's password and
post both to `/link`, which answers with the token pair. This is needed once; later sign-ins get a `code`.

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
| `error` = `account_unavailable` | The linked account is suspended, locked or deleted | Offer support |
| `error` = `oauth_failed` | The user cancelled, Google or this service did not answer as expected, or no account could be created from the Google identity | Start again once; if it ends the same way, do not retry, and offer registration with another address or support |

Without a valid sign-in there is no address to go back to, so these two are JSON and no redirect:

| Status | Code | Meaning |
|---|---|---|
| 400 | `OAUTH_STATE_MISMATCH` | The sign-in is unknown, used or older than 10 minutes, or was started in another browser. Start again. With two tabs open at once, only the one that started last can finish |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The sign-in could not be checked. Start again later |

Limit: 30 a minute, together with start, exchange and link.

### `POST /api/v1/auth/oauth/google/exchange`

Body: `{"code": "<code of the redirect>"}`. Answer: `200` with a token pair whose `amr` is `["google"]`. The code works once, whatever
the answer is.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `INVALID_CODE` | The code is unknown, used or older than 60 seconds | Start the sign-in again |
| 401 | `ACCOUNT_UNAVAILABLE` | The account was suspended, locked or deleted in the meantime | Offer support |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | No session could be started, and the code may be used up | Start the sign-in again later |

Limit: 30 a minute, together with start, callback and link.

### `POST /api/v1/auth/oauth/google/link`

Links the Google account to the account with the same address, once its password proves whose it is. Body:
`{"link_code": "<link_code of the redirect>", "password": "<the account's password>"}`. Answer: `200` with a token pair whose `amr` is
`["google"]`. An account that was not verified yet is verified with it: Google has proved the address.

The code works once, whatever the answer is, and for 5 minutes. After a wrong password start the Google sign-in again to get a new one. Only
a 422 does not use it up.

| Status | Code | Meaning | What to do |
|---|---|---|---|
| 400 | `INVALID_CODE` | The code is unknown, used, older than 5 minutes, or a `code` for `/exchange` | Start the sign-in again |
| 401 | `INVALID_CREDENTIALS` | Wrong password, or an account that is locked, suspended or deleted. The answer does not tell which | Start the sign-in again and ask again, or offer support |
| 409 | `OAUTH_SUBJECT_LINKED` | The Google account was linked to another account in the meantime. Nothing was linked | Start the sign-in again; it opens that account |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | No session could be started. The Google account may be linked already | Start the sign-in again later |

A wrong password counts like one at login: five lock the account for 30 minutes.

An account that somebody else registered with the user's address cannot be linked, because nobody can tell the user its password. Offer
support.

Limit: 30 a minute, together with start, callback and exchange.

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

Answer: `200` with the public keys that sign the tokens. `{"keys": []}` means that this environment signs with a shared secret.
