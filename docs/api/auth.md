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
| `mfa` | Whether a second factor was completed. Always `false` until MFA exists |
| `jti` | Token ID |
| `iss` | `solace-ai` |
| `aud` | `solace-ai-api` |
| `iat` | Issued at |
| `nbf` | Not valid before |
| `exp` | Expires at |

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
- Email to an address at an international domain is not delivered yet, so such an account gets no link and cannot be verified. Ask
  for another address when the domain has letters outside ASCII or a part that starts with `xn--`.

| Status | Code | Meaning |
|---|---|---|
| 422 | `VALIDATION_ERROR` | Invalid address, weak password, blank name, invalid locale or time zone |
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

Needs an access token. Deletes the account and logs out every device. Answer: `204`.

| Status | Code | Meaning |
|---|---|---|
| 400 | `BAD_REQUEST` | The deletion did not finish. The devices can be logged out already |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | The message says whether the account is deleted. Some devices may still be logged in |

The profile itself is `GET` and `PUT /api/v1/users/me`. `PUT` takes the same `locale` forms as register.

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
| 401 | `SESSION_EXPIRED` | The session has ended: a logout, a password change, 60 minutes without a refresh, or 30 days since the sign-in | Log in |
| 401 | `REFRESH_REUSED` | The token was used before. This session is ended; the user's other sessions go on | Log in, and tell the user |
| 401 | `ACCOUNT_UNAVAILABLE` | The account is suspended, deleted or not active. This session is ended | Log out |
| 401 | `INVALID_TOKEN` | The token names no session (it is from an old version) | Log in |
| 401 | `INVALID_TOKEN_TYPE` | An access token was sent. Nothing is ended | Correct the client |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | Could not be checked, or a session could not be ended yet | Keep the tokens and send the same request again |

Limit: 30 a minute.

### `POST /api/v1/auth/logout`

Needs an access token. Ends the session of that token; the user's other devices stay logged in. Answer: `204`.

After a 503 `IDENTITY_BACKEND_UNAVAILABLE` the session may still be open. Send the request again. If the repeat is a 401, the session is ended.

Limit: 30 a minute, together with revoke-token.

### `POST /api/v1/auth/revoke-token`

Needs an access token in `Authorization`. Stops that one token and leaves its session open, so its refresh token still works. To log
out, use logout. Answer: `204`.

Limit: 30 a minute, together with logout.

## Google sign-in

Both routes are a 404 `NOT_FOUND` unless the operator configured Google.

### `GET /api/v1/auth/oauth/google/start`

Open it in the browser. Answer: `302` to Google. Limit: 30 a minute, together with the callback.

### `GET /api/v1/auth/oauth/google/callback`

Google sends the browser here with `code` and `state`. Answer: `200` with a token pair as JSON. It creates the account on the first
sign-in, already verified, or signs in to the account with that address.

| Status | Code | Meaning |
|---|---|---|
| 400 | `BAD_REQUEST` | `state` is unknown, used or older than 10 minutes, or no account could be created from the Google identity (an international domain, for example). Start again once; if it ends the same way, do not retry, and offer registration with another address or support |
| 401 | `UNAUTHORIZED` | Google's identity token could not be verified |
| 403 | `FORBIDDEN` | The account is suspended, locked or deleted |
| 502 | `HTTP_502` | Google did not answer as expected. Start again |
| 503 | `IDENTITY_BACKEND_UNAVAILABLE` | No session could be started. Try again later |

Limit: 30 a minute, together with start.

## Keys

### `GET /.well-known/jwks.json`

Answer: `200` with the public keys that sign the tokens. `{"keys": []}` means that this environment signs with a shared secret.
