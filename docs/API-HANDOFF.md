# Solace-AI API Handoff (for frontend team)

> **Audience**: The web + mobile frontend repo (separate codebase).
> **Purpose**: The index of what the frontend needs: base URLs, sign-in, the public endpoints and the chat protocol.
> The details are in two contracts: [`docs/api/auth.md`](api/auth.md) (sign-in, tokens, account) and
> [`docs/api/orchestrator.md`](api/orchestrator.md) (chat: REST bodies, errors, WebSocket frames, close codes, limits).

---

## 1. Base URLs

| Environment | Base URL |
|------------|----------|
| Local dev (docker-compose) | `http://localhost:8000` (orchestrator) |
| Auth endpoints (local) | `http://localhost:8001` (user-service) |
| Production (VPS) | `https://api.{your-domain}` (Caddy-routed) |
| Auth (production) | `https://auth.{your-domain}` |

Caddy terminates TLS; every internal service is reached via the
domain-based routing in [`Caddyfile`](../Caddyfile).

---

## 2. Authentication

The contract for sign-in is [`docs/api/auth.md`](api/auth.md): register, email verification, login, refresh, logout,
reauth, password change, account deletion, consent, Google sign-in (off unless the operator configured it) and account
linking, with every error code.

All other calls send `Authorization: Bearer <access_token>`.

---

## 3. Public endpoints

The patient apps call two services: the chat service (`api.` host) and the user service (`auth.` host). The `api.` host
also forwards `/api/v1/notifications/crisis-alerts` and everything below it to the notification service. That is for clinicians and for the
one-time link in a crisis page; the patient apps do not call it. The other services are internal.

| Service | Endpoint | Method | Purpose |
|---------|----------|--------|---------|
| Orchestrator | `/api/v1/orchestrator/chat` | POST | Send one message |
| Orchestrator | `/api/v1/orchestrator/batch` | POST | Send up to 10 messages |
| Orchestrator | `/api/v1/orchestrator/sessions` | POST | Create a conversation session |
| Orchestrator | `/api/v1/orchestrator/sessions/{session_id}/history` | GET | Conversation history (owner only) |
| Orchestrator | `/api/v1/orchestrator/ws/{session_id}` | WS | Chat on a socket |
| Orchestrator | `/api/v1/orchestrator/agents` | GET | List of the parts of the service |
| User | `/api/v1/auth/*` | | Sign-in, see [auth.md](api/auth.md) (includes `/auth/reauth`) |
| User | `/api/v1/users/me` | GET, PUT, DELETE | Profile with the optional phone number; DELETE deletes the account |
| User | `/api/v1/users/me/password` | POST | Change the password |
| User | `/api/v1/users/me/preferences` | GET, PUT | Preferences: notifications, data sharing, theme, language, accessibility |
| User | `/api/v1/users/me/consent` | GET, POST | Consent records |
| User | `/api/v1/users/{user_id}` | GET | One profile: your own, or a patient's for a clinician who may see it |
| User | `/.well-known/jwks.json` | GET | Public keys of the tokens, see [auth.md](api/auth.md) |

For staff only. The patient apps do not call these:

| Service | Endpoint | Method | Purpose |
|---------|----------|--------|---------|
| User | `/api/v1/users/account-setup` | POST | First password of an account that an operator made, see [auth.md](api/auth.md) |
| User | `/api/v1/users/on-call-clinicians` | GET | Clinicians on call (admin), primaries first; `backup` says who is paged after them |
| User | `/api/v1/users/{user_id}/on-call` | PUT | Put a clinician on call (admin) |
| User | `/api/v1/admin/clinicians/{user_id}/on-call` | PUT | On call and backup (admin) |
| User | `/api/v1/admin/assignments` | GET, POST, DELETE | List, make or end the assignments of patients to clinicians (admin) |
| User | `/api/v1/admin/erasure-requests/{request_id}` | GET | State of a deletion (admin) |
| Notification | `/api/v1/notifications/crisis-alerts` | GET | The alerts in one status, newest first (clinician, admin). `status` is `open` or `acknowledged`. The alert about oneself is left out |
| Notification | `/api/v1/notifications/crisis-alerts/ack/{token}` | GET, POST | Page of the one-time link, without a login |
| Notification | `/api/v1/notifications/crisis-alerts/sign-in` | GET | Page on which a clinician signs in, sees the alerts, and acknowledges and resolves one by its id. The mails lead there as `.../sign-in#<alert_id>`: the id stays in the fragment, so no server sees it |
| Notification | `/api/v1/notifications/crisis-alerts/{alert_id}/acknowledge` | POST | Acknowledge an alert (clinician, admin). Send `{"level": ...}`, the level that was shown: 409 `ALERT_LEVEL_CHANGED` if the alert is open at another one |
| Notification | `/api/v1/notifications/crisis-alerts/{alert_id}/resolve` | POST | Resolve an alert (clinician, admin). Send `{"level": ...}`: 409 `ALERT_LEVEL_CHANGED` at another level, 409 `ALERT_NEWER_CRISIS` while a rise or a newer crisis is not acknowledged; `message` says what to do, and a `crisis_at` in the answer is sent back to resolve. 403 `OWN_ALERT` for the alert about oneself (also on acknowledge) |

That page calls three routes of this table (the list, acknowledge by id and resolve by id) and the three sign-in routes named
here, and nothing else, all on its own origin. It never calls the one-time link. For it the `api.` host also passes on
`POST /api/v1/auth/login`, `POST /api/v1/auth/mfa/verify` and `POST /api/v1/auth/logout`, spelled exactly like this. An app uses
the `auth.` host for these and for every other sign-in route.

The staff app calls the alert routes from the browser like the other routes: with the bearer of a clinician or admin who
signed in with a second factor. Without the second factor the answer is 403 `MFA_REQUIRED`. Read the header `X-Advice` of
the answer: it says what the app should have sent. A refusal by these routes has the form `{"detail": ...}`, where the
other services send `{"error": ...}` (section 5): `detail` is a text, or an object with `code`. Their 413, 422 and 429 have
the form `{"error": ...}`.

---

## 4. Chat protocol (IF-12)

The contract is [`docs/api/orchestrator.md`](api/orchestrator.md). In short:

- The socket takes the token as a subprotocol: `solace.v1` and `bearer.<access token>`. The `?token=` query parameter
  is deprecated.
- The app sends `chat.message`, `ping` and `auth` frames. The server sends `connected`, `safety.alert`,
  `chat.response`, `error`, `auth.ok` and `pong`.
- After a reconnect the app reads the history. The server does not send missed frames again.
- Chat needs five consents (claim `cns` in the access token), the statement that the person is 18 or older among them. The
  signup asks for them, and for the crisis contact: see [auth.md](api/auth.md#the-signup-screen-by-screen).

---

## 5. Responses and crisis resources

There is **no `{status, data, meta}` envelope**: a successful call returns the endpoint's model directly. Ids for
support are in the response headers `X-Request-ID` and `X-Correlation-ID`.

An error has the form `{"error": {"code": "...", "message": "..."}}`, with `details` for a 422. Decide on `code`, not
on `message`. The codes of each route are in the two contracts.

### Crisis resources

A crisis reply carries what to show the user: `crisis` of `POST /chat`,
of `/batch` and of a refused message, the `safety.alert` frame, and
`crisis_resources` of a 429 on those routes. Each has the list of resources
and a `resources_version`.

- **They follow the locale of the user's profile**, which the access token
  carries as `loc` ([auth.md](api/auth.md)). No request field, query
  parameter or header changes them. After a change of the profile locale,
  refresh the token once.
- A locale without resources of its own gets the generic fallback, with
  `resources_version` `fallback-1.0.0`. Today only `en-US` has its own;
  another language with the region US or a US territory (`es-US`, `es-PR`)
  gets it too. `en` gets the
  fallback: always send the region. A token without `loc`, and a 429
  without a valid token, get the `en-US` ones.
- **Render the list exactly as it is sent**: every entry, in this order. Do
  not add, translate or replace a number, and keep no copy in the app. Each
  entry has a `name`, a `contact` and a `kind`. `contact` is a text to show
  and not always a number. With `kind` `url` it is a web address: show it as
  a link. The fallback has such an entry.

---

## 6. Rate limits

The chat limits are in [`docs/api/orchestrator.md`](api/orchestrator.md#limits), the sign-in limits in
[`docs/api/auth.md`](api/auth.md). A 429 of a chat message route carries crisis resources: show them.

The crisis-alert routes allow 60 requests a minute for one signed-in user, and for one address without a login (the page
`sign-in` too). The one-time links have their own 60 a minute for one address. When the store of the counters is down, the alert routes stay open, after some seconds with five times these
limits. A 429 of these routes comes after 2 seconds, and in a flood after up to 6; so do the preflights of one address above
60 a minute. Write these paths exactly as here: the edge answers any other spelling (upper case, a double slash) with 404.
On these routes it passes on only `Authorization`, `Content-Type`, `Origin`, `X-Request-ID`, `X-Correlation-ID` and what a
preflight sends.

On both hosts all headers of a request together may have at most 16 KB; more gets 431.

A body may have at most 64 KB on the `auth.` host, 8 KB on the crisis-alert routes and 1 MB on the chat routes; a larger
one gets 413 `REQUEST_TOO_LARGE`. An address that keeps many requests without a valid token unfinished gets 429
`TOO_MANY_OPEN_REQUESTS`: wait for `Retry-After` seconds. A chat message without a valid token gets 401 instead.

---

## 7. CORS

Production allows only `https://{your-frontend-domain}`. For local
dev set `CORS_ALLOWED_ORIGINS=http://localhost:3000` in `.env`. The same setting opens the chat service, the user service
and the crisis-alert routes of the notification service to the app. The rest of the notification service stays closed.

---

## 8. Required frontend env vars

```
NEXT_PUBLIC_API_BASE_URL=https://api.{domain}
NEXT_PUBLIC_AUTH_BASE_URL=https://auth.{domain}
# WS: append /{session_id} at connect time; the token goes in the subprotocol, not in the URL
NEXT_PUBLIC_WS_URL=wss://api.{domain}/api/v1/orchestrator/ws
```

---

## 9. OpenAPI specs

`/openapi.json` and `/docs` are served only outside staging and production, and the public hosts never route them.
In local development: `curl -fsS http://localhost:8000/openapi.json` (chat) and
`curl -fsS http://localhost:8001/openapi.json` (user).

---

## 10. Test data

There is no demo login. Register a test account. The script
[`scripts/seed_demo_data.py`](../scripts/seed_demo_data.py) writes synthetic records for staging checks; it creates
no account that you can sign in with.
