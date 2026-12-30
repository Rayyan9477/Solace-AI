# Chat API contract (orchestrator)

This page is the contract between the chat service and the web and mobile apps. The code is the contract (D-11) and this
page describes it: `services/orchestrator_service/src/api.py` and `websocket.py`. A change to a chat route or frame
changes this page too. `services/orchestrator_service/tests/test_mvp_072_client_contract.py` compares the two.

Base URL: `https://api.<domain>`, locally `http://localhost:8000`. Bodies are JSON. All examples use made-up values.

Sign-in and tokens are in [auth.md](auth.md).

## Rules for the app

1. **Crisis first.** When an answer has a `crisis` object, or a `safety.alert` frame comes, show the resources at once.
   This is true for every status: 200, 403, 404, 422 and 429, for an item of a batch, and at any time on a socket.
2. **Decide on the code**, never on the message text. Messages can change.
3. **Ignore what you do not know**: a new field, or a new `degraded` code.
4. **Do not send a chat message again by yourself.** It is not safe to repeat: it can be in the history twice. When no
   answer comes, read [After a lost answer](#after-a-lost-answer).
5. **Never tell the user that a person was informed.** The API does not say so.

## Token and consent

Send the access token in every REST request: `Authorization: Bearer <access token>`. A socket takes it as a subprotocol
(see [WebSocket](#websocket)).

Chat needs consent. The access token must hold the claim `cns` with `ok: true`. It is written when the token is issued.
So after the user accepted the current documents, refresh the token once. Refresh once as well when `cns.version` is
`unknown`. See [auth.md](auth.md).

Without consent, `/chat`, `/batch` and the socket refuse. `/sessions`, the history and `/agents` still work, so users
can read their own data.

## Crisis resources

The `crisis` object has four fields:

```json
{
  "level": "HIGH",
  "categories": ["suicidal_ideation"],
  "resources": [{"name": "Example Crisis Line", "contact": "000", "kind": "phone"}],
  "resources_version": "example-1"
}
```

- `level` is `ELEVATED`, `HIGH` or `CRITICAL`. Below `ELEVATED`, `crisis` is `null`.
- **Show every entry as it is sent, in this order.** Do not add, translate or replace a number. Keep no copy of this list
  in the app.
- `contact` is a text to show. It is not always a number. With `kind` `url` it is a web address: show it as a link.
  `kind` is `phone`, `text` or `url`.
- The resources follow the claim `loc` of the access token. No field, query parameter or header changes them. On a
  socket, the last accepted token counts.
- A locale with the region `US` or a US territory (`PR`, `GU`, `VI`, `AS`, `MP`) gets the US resources, in any language
  (`es-US` or `es-PR` too). Every other locale gets the general
  list, with `resources_version` `fallback-1.0.0`. `en` without a region is one of them: always send the region. A token
  without `loc`, and a 429 without a valid token, get the `en-US` list.
- On a screen where the server sends nothing (no consent yet, no connection), show your own short crisis notice. Point
  to local emergency services. Put no number there that you did not check for the user's country.

## REST

### `POST /api/v1/orchestrator/chat`

One message. Only `message` is required: a text of 1 to 4000 characters, under this name. A body that has the text under
another name, or as a list, gets a 422 and the text is **not** checked for a crisis.

```json
{
  "message": "example message",
  "thread_id": "00000000-0000-4000-b000-000000000001",
  "session_id": "00000000-0000-4000-c000-000000000001"
}
```

- `thread_id` continues a conversation. It is a UUID, or `<your user id>:<session id>` (the form that a socket uses).
  For a new one, get it from `POST /sessions` first, or make a UUID yourself. You can leave it out, but then only the
  answer names the new thread: if the answer is lost, you cannot find the message.
- `session_id` is the id under which a new conversation is kept. A new one is made when you leave it out. It belongs to
  the thread: with a later message of the thread you can leave it out, and another one changes nothing. The answer names
  the one that the thread has.
- Other fields are ignored. A `user_id` is ignored: the user is the one of the token.

Answer `200`:

```json
{
  "response": "Example reply.",
  "thread_id": "00000000-0000-4000-b000-000000000001",
  "session_id": "00000000-0000-4000-c000-000000000001",
  "turn_id": "00000000-0000-4000-d000-000000000001",
  "crisis": null,
  "degraded": [],
  "agents": ["chat"],
  "request_id": "00000000-0000-4000-e000-000000000001"
}
```

- A failure inside the turn is still a `200`. `degraded` then says what did not work, and `crisis` is there when the
  message calls for it.
- A turn can take up to about 20 seconds. Wait at least 25 seconds before you give up. A crisis message is answered
  faster.
- When `degraded` holds `thread_registry_unavailable`, `thread_id` is **new** and is not the one that you sent. You can
  go back to your old `thread_id` later.

### `POST /api/v1/orchestrator/batch`

At most 10 messages in one request. The body is a list of `/chat` bodies.

```json
[
  {"message": "first example message", "thread_id": "00000000-0000-4000-b000-000000000001"},
  {"message": "second example message", "thread_id": "00000000-0000-4000-b000-000000000002"}
]
```

Answer `200`: a list in the order of the messages. Each item is a `/chat` answer, or an error. `crisis` is in an error
item only when there is one.

```json
[
  {
    "response": "Example reply.",
    "thread_id": "00000000-0000-4000-b000-000000000001",
    "session_id": "00000000-0000-4000-c000-000000000001",
    "turn_id": "00000000-0000-4000-d000-000000000001",
    "crisis": null,
    "degraded": [],
    "agents": ["chat"],
    "request_id": "00000000-0000-4000-e000-000000000001"
  },
  {"error": {"code": "THREAD_NOT_FOUND", "message": "Thread not found", "request_id": "00000000-0000-4000-e000-000000000001"}}
]
```

- Each message counts against the limit of `/chat`, 30 messages a minute for one user. A message over it gets an error
  item with the code `RATE_LIMIT_EXCEEDED` and no reply; the others are answered, the most urgent ones first. Its text
  was checked: look at `crisis`. Let the user send it again after a minute.
- Give each message a `thread_id`, also in a new conversation. Without it you cannot find a lost answer.
- Two messages run at the same time. The most urgent ones start first.
- More than 10 messages are a `422`. No message gets a reply, but the text is checked for a crisis: look at `crisis`.
- One invalid message also refuses the whole batch with a `422`.
- A batch without a crisis message can take up to about 20 seconds for every two messages. This is about 100 seconds for
  10 messages. Wait that time and 5 seconds more: wait 105 seconds for 10 messages. For a quick answer send fewer
  messages. When no answer comes, read the history of each thread first: see
  [After a lost answer](#after-a-lost-answer).
- A batch with a crisis message (`HIGH` or `CRITICAL`) is answered after about 3 seconds. An item that is not done then
  has the code `turn_timeout` and a short safe reply, or a crisis reply. It can have a `crisis` object. **Do not send it
  again**: its turn usually goes on, and the real reply comes into the history later, as in the table there.
- A crisis message that waited too long for its turn gets no turn. It and its reply are then not in the history. Keep the
  crisis reply and the resources of this answer on the screen, and do not wait for another reply.
- A calm message can wait for the two before it. When the token ends in that time, or the user withdraws a consent, the
  message gets no turn and has the code `auth_expired`. It is not in the history. Its text was checked: look at `crisis`.
  Refresh the token, then let the user send it again.

### `POST /api/v1/orchestrator/sessions`

Makes a new `session_id` and `thread_id`. Call it before the first message of a new conversation over REST.

Send a JSON body. All its fields are optional, so `{}` is enough. A request without a body gets a `422`.

```json
{"initial_context": "example context", "metadata": {"source": "example"}}
```

Answer `200`:

```json
{
  "session_id": "00000000-0000-4000-c000-000000000001",
  "thread_id": "00000000-0000-4000-b000-000000000001",
  "created_at": "2026-01-01T00:00:00+00:00",
  "metadata": {"source": "example", "user_id": "00000000-0000-4000-a000-000000000001", "initial_context": true}
}
```

A socket does not use this `thread_id` by itself. Its own thread is `<user id>:<session id>`, and `connected` names it.

### `GET /api/v1/orchestrator/sessions/{session_id}/history`

```http
GET /api/v1/orchestrator/sessions/00000000-0000-4000-c000-000000000001/history?thread_id=00000000-0000-4000-b000-000000000001&limit=50
```

`thread_id` is required and decides which conversation you get. `limit` is 1 to 200, default 50.

Answer `200`, the newest messages, oldest first:

```json
{
  "thread_id": "00000000-0000-4000-b000-000000000001",
  "messages": [
    {"message_id": "m-1", "role": "user", "content": "example message", "timestamp": "2026-01-01T00:00:00+00:00"},
    {"message_id": "m-2", "role": "assistant", "content": "Example reply.", "timestamp": "2026-01-01T00:00:02+00:00"}
  ],
  "message_count": 2,
  "last_activity": "2026-01-01T00:00:02+00:00"
}
```

- A message has `message_id`, `role`, `content` and `timestamp` only. `role` is `user`, `assistant` or `system`.
- `message_count` is the number of messages in this answer, not in the whole thread.
- The service deletes conversations that were idle for a long time (30 days in the standard setup). The history is then
  empty.

| Status | Code | Meaning | What the app should do |
|---|---|---|---|
| 404 | `THREAD_NOT_FOUND` | No such thread, or it is another user's | Start a new thread with `POST /sessions`. When you look for a lost message, read again: see [After a lost answer](#after-a-lost-answer) |
| 503 | `HISTORY_UNAVAILABLE` | The history cannot be read now. It is not empty | Keep what you show and try again later |

### `GET /api/v1/orchestrator/agents`

A fixed list of the parts of the service, for information. It needs no token.

```http
GET /api/v1/orchestrator/agents
```

```json
{"agents": [{"type": "safety", "priority": 0, "description": "Crisis detection and safety monitoring", "always_active": true}], "total_agents": 7}
```

## Errors

Every error has this form. A `422` also has `error.details` (a list of `field`, `message` and `type`, never the value
that you sent).

```json
{
  "error": {"code": "CONSENT_REQUIRED", "message": "Chat needs your consent. Accept the current documents, then refresh your access token", "request_id": "00000000-0000-4000-e000-000000000001"},
  "crisis": null
}
```

`crisis` is a top-level key beside `error`. It comes with `403`, `404` and `422` of `/chat` and `/batch`. The refused
message gets no reply and is not stored in the thread, but it is checked, and a `HIGH` or `CRITICAL` one alerts a
clinician. A refused batch has one `crisis` object, for its most urgent message.

A `429` on `/chat` and `/batch` has the resources in every case, and `crisis` when the text was checked in time:

```json
{
  "error": {"code": "RATE_LIMIT_EXCEEDED", "message": "Too many requests. Please retry later."},
  "crisis_resources": [{"name": "Example Crisis Line", "contact": "000", "kind": "phone"}],
  "resources_version": "example-1",
  "crisis": null
}
```

**Show `crisis_resources` to the user** with every such `429`.

| Status | Code | Meaning | What the app should do |
|---|---|---|---|
| 400 | `BAD_REQUEST` | The request could not be read | Correct the client |
| 401 | `UNAUTHORIZED` | No token, or it is expired, invalid or ended | Refresh once; if that fails, log in |
| 403 | `CONSENT_REQUIRED` | Consent is missing | Show `crisis` if set. Ask for consent, then refresh the token |
| 404 | `THREAD_NOT_FOUND` | The thread is not yours, or the id has a wrong form | Show `crisis` if set. Send it in a new thread, with a `thread_id` from `POST /sessions`, only if the user wants |
| 413 | `REQUEST_TOO_LARGE` | The body is over the size limit. The text is not checked | Send a shorter body |
| 422 | `VALIDATION_ERROR` | The body or a parameter does not fit | Show `crisis` if set. Correct the input |
| 429 | `RATE_LIMIT_EXCEEDED` | Too many requests | Show `crisis_resources`. Wait for `Retry-After` seconds |
| 429 | `RATE_LIMITED` | A route refused with its own limit. No chat route does this today | Wait, then try again |
| 500 | `INTERNAL_ERROR` | A fault in the service | Report the `X-Request-ID` header |
| 503 | `HTTP_503` | The service is starting or stopping | Try again after a short wait |

The order of checks for `/chat` is: rate limit (429), token (401), body (422), consent (403), thread (404).

Every response has the header `X-Request-ID`. The body of a `429` has no `request_id`.

## Degraded codes

`degraded` is a list of codes in a `/chat` answer and a `chat.response` frame. The reply is still shown. The codes are
for your logs and support. New codes can appear: ignore the ones that you do not know.

| Code | Meaning | What the app should do |
|---|---|---|
| `thread_registry_unavailable` | The thread could not be checked. `thread_id` in the answer is new | Keep your old `thread_id` for later |
| `turn_timeout` | The turn was not done in time | Show the reply. Do not send again |
| `auth_expired` | Only in `/batch`: the token ended while the message waited. It got no turn | Show `crisis` if set. Refresh the token. Let the user send again |
| `internal_error` | The turn failed. The reply is a safe one | Show the reply. Let the user send again |
| `graph_error` | The reply could not be made | Show the reply |
| `checkpoint_unavailable` | The conversation could not be read or saved. Later replies can lack context | Show the reply |
| `crisis_alert_publish_failed` | The alert for staff is not confirmed | Show the resources. Do not say that someone was told |
| `crisis_alert_publish_pending` | The alert for staff is still on its way | Show the resources |
| `crisis_event_publish_failed` | The same, seen by a part of the service | Show the resources |
| `crisis_event_unpublished` | The same, seen by a part of the service | Show the resources |
| `safety_service_timeout` | The second safety check was too slow. The first one ran | Show the reply |
| `safety_service_unavailable` | The second safety check did not answer. The first one ran | Show the reply |
| `safety_llm_unavailable` | The second safety check ran without the language model. Its other layers and the first check ran | Show the reply |
| `llm_unavailable` | The language model did not answer. The reply is simpler | Show the reply |
| `llm_timeout` | The language model was too slow | Show the reply |
| `llm_bad_response` | The answer of the language model could not be read. The reply is simpler | Show the reply |
| `therapy_unavailable` | The therapy part did not answer | Show the reply |
| `therapy_turn_failed` | The therapy part failed on a message at risk. The reply is a safe one with the crisis resources | Show the reply and, if set, `crisis` |
| `diagnosis_unavailable` | The diagnosis part did not answer | Show the reply |
| `personality_unavailable` | The style part did not answer | Show the reply |
| `personality_words_only` | The style part read the message without the language model, or could read nothing in it. The style fits less well | Show the reply |
| `assessment_unavailable` | The assessment part did not answer | Show the reply |
| `memory_unavailable` | The memory part did not answer. The reply can lack context | Show the reply |
| `memory_context_unavailable` | The same, seen by a part of the service | Show the reply |
| `session_store_unavailable` | A part could not read its session | Show the reply |
| `session_persist_failed` | A part could not save its session | Show the reply |
| `treatment_plan_unavailable` | The plan could not be read | Show the reply |
| `reasoning_timeout` | A part did not finish its analysis in time | Show the reply |
| `reasoning_failed` | A part could not finish its analysis | Show the reply |

## After a lost answer

An answer can get lost: the network fails, the app stops, or a socket closes. A turn that has begun usually goes on.
Its message and its reply come into the history at its end. **A message that is not there yet can still be running.**

To read the history you need the `thread_id`. For a new conversation over REST, get one from `POST /sessions` first, or
make a UUID yourself, and send it with the message. The frame `connected` names the thread of a socket. Without a
`thread_id` you cannot look for the message: mark it as not sent and let the user send it again.

1. Read the history of the thread, and again every few seconds. A `404` here means that the message is not there yet.
   After a `503`, or when you get no answer, read again.
2. The message is there with its reply: show the reply.
3. The message is not there, in an answer (`200` or `404`) that you got after the time in this table: it got no turn, or
   it was not stored in this thread. In the app, mark it as not sent and let the user send it again. Do not send it by
   yourself.
4. The message is there after that time, but without a reply: the turn did not finish. Show the message without a reply.

| What has no answer | How long to read the history |
|---|---|
| A message to `/chat` | Until 25 seconds after you sent it |
| A batch | Until the waiting time of the [batch](#post-apiv1orchestratorbatch) is over, 105 seconds for 10 messages |
| A message on a socket that is still open | Until 25 seconds after you sent it, or after the answer to the message before it. Then close the socket and go on with the last row |
| Messages on a socket that the server closed with `1000`, `4401`, `4403` or `4429` | Once. They got no turn |
| Messages on a socket that ended in any other way: the connection was lost, your app closed it, or the server closed it with another code (such as `1009`, `1011` or `1012`) | Until 65 seconds after the end |

When your app closes the socket itself, it can see `1000` too. Then the last row counts: a turn that runs goes on.

Messages on a socket run one after the other. When the server knows that the connection is lost, it starts no more
turns: the messages that waited never come into the history. But it can take 40 seconds until it knows, and until then
it starts turns, also for a message that the network held back.

In rare cases a message arrives even later than the table says. So read the history once more before the user sends the
message again.

**A crisis can be in a message without an answer.** The server checks each message that it received, also one without a
turn. But a `safety.alert` or a `crisis` object that you missed is not sent again, and the history does not show it. So
while a message has no reply, show your own short crisis notice (see [Crisis resources](#crisis-resources)).

## WebSocket

### `GET /api/v1/orchestrator/ws/{session_id}`

`wss://api.<domain>/api/v1/orchestrator/ws/{session_id}`. Use a UUID as `session_id`, and keep it for the whole
conversation.

Send the token as a subprotocol. This is the header `Sec-WebSocket-Protocol: solace.v1, bearer.<access token>`. The
server answers with `solace.v1`.

```js
const socket = new WebSocket(url, ["solace.v1", "bearer." + accessToken]);
```

The query parameter `?token=<access token>` still works but is deprecated: a URL can end up in logs.

A bad or expired token refuses the handshake. A real client sees **HTTP 403**, not a close code. A browser only sees a
failed connection. Refresh the token and connect once more.

### Frames from the app

Send JSON text frames. The server handles one frame at a time, in order. So the answer to a `ping` or `auth` can wait
for a turn that runs.

A chat message. `client_message_id` is optional; it must be a string, and the reply repeats it. `thread_id` is optional;
without it the message goes to the thread of the socket.

```json
{"type": "chat.message", "content": "example message", "client_message_id": "c-1", "thread_id": "00000000-0000-4000-b000-000000000001"}
```

The old form is still read. A frame without `type` is treated the same way. Do not use it in new code.

```json
{"type": "message", "message": "example message"}
```

A ping. Send one at least every few minutes, or the server closes an idle socket.

```json
{"type": "ping"}
```

A new access token. An `auth` frame carries no message.

```json
{"type": "auth", "token": "<new-access-token>"}
```

### Frames from the server

`connected` is always the first frame of an accepted socket. It does not come when consent is missing or there are too
many sockets.

```json
{
  "type": "connected",
  "session_id": "00000000-0000-4000-c000-000000000001",
  "thread_id": "00000000-0000-4000-a000-000000000001:00000000-0000-4000-c000-000000000001",
  "connection_id": "00000000-0000-4000-f000-000000000001",
  "last_turn_id": null,
  "recovery": "history"
}
```

`safety.alert` comes **before** the reply of a crisis message, and before the error of a refused frame. Show the
resources at once.

```json
{
  "type": "safety.alert",
  "level": "HIGH",
  "categories": ["suicidal_ideation"],
  "resources": [{"name": "Example Crisis Line", "contact": "000", "kind": "phone"}],
  "resources_version": "example-1"
}
```

The reply to one message:

```json
{
  "type": "chat.response",
  "content": "Example reply.",
  "thread_id": "00000000-0000-4000-b000-000000000001",
  "turn_id": "00000000-0000-4000-d000-000000000001",
  "client_message_id": "c-1",
  "degraded": [],
  "agents": ["chat"]
}
```

An error. It has no `client_message_id`; it is about the oldest frame that has no answer yet.

```json
{"type": "error", "code": "UNSUPPORTED_FRAME", "message": "The frame type is not supported"}
```

The answers to `auth` and `ping`:

```json
{"type": "auth.ok"}
```

```json
{"type": "pong"}
```

| Error `code` | Meaning | What the app should do |
|---|---|---|
| `UNSUPPORTED_FRAME` | Unknown `type`. The socket stays open | Correct the client |
| `INVALID_FRAME` | Not JSON, a wrong field, no text, more than 4000 characters, or a frame over the byte limit | Do not send the same frame again. A long message can go to `POST /chat` if it fits there |
| `INTERNAL` | The turn failed, or the service is not ready | Let the user send again |
| `RATE_LIMITED` | Too many messages. This one got no turn | Wait a minute. A second one in that minute closes the socket |
| `AUTH_EXPIRED` | The token is not valid any more, or the new one is not of the same user. The server closes with `4401` | Refresh, then connect again. Every message without a reply got no turn |
| `CONSENT_REQUIRED` | Consent is missing. The server closes with `4403` | Show the consent screen and a crisis notice. Refresh after consent. Every message without a reply got no turn |

### New token on an open socket

Send `auth` before the old token expires, and wait for `auth.ok`. The new token must be of the same user. The server
checks the token with every frame, and every few seconds on a quiet socket, so an expired or revoked token ends the
socket soon.

A new token without consent ends the socket with `CONSENT_REQUIRED` and `4403`.

When the server closes the socket with `1000`, `4401`, `4403` or `4429`, it still checks the messages that it did not
answer. A `safety.alert` can come at any time before the close, also after the error frame. So keep reading until the
socket is closed. These messages got no turn and are not in the history: mark them as not sent.

For any other end of a socket, see [After a lost answer](#after-a-lost-answer). A turn that runs then goes on, and its
message can still come into the history. Do not mark it as not sent at once.

### Close codes

| Close code | Meaning | What the app should do |
|---|---|---|
| `1000` | No frame for 300 seconds | Connect again when the user comes back |
| `1009` | A frame over 16384 bytes. **Nothing was read, and nothing was checked for a crisis** | Never send such a frame. Check the size before you send |
| `1011` | The service is not ready | Connect again after a short wait |
| `4401` | The token is not valid any more, or the account was closed. Before the handshake is done it shows as HTTP 403 | Refresh, then connect again; if that fails, log in |
| `4403` | After the error `CONSENT_REQUIRED`: consent is missing. Without an error frame: the thread is not yours | Consent screen. For a thread: use your own `thread_id`, or a new `session_id` |
| `4429` | Too many sockets (no `connected` frame), too many messages, or too many other frames. No error frame | Close other sockets, wait a minute, or use REST |

For any other close, connect again and wait longer each time: 1, 2, 4, 8, then 30 seconds.

### Reconnect

- Connect again with the same `session_id`: the thread is the same.
- Compare `last_turn_id` of `connected` with the `turn_id` of the last reply that you have.
- Read the history when they differ, when `last_turn_id` is `null`, or when a message of yours has no reply. The value
  can be one turn behind, so an open message always needs the history.
- An open message that is not in the history can still be running, or it never got a turn.
  [After a lost answer](#after-a-lost-answer) says how long to wait, and what to do then.
- `last_turn_id` is about the socket's own thread, not about another thread that a frame named.
- `recovery` is always `history`. The server does not send missed frames again, also not a `safety.alert`. The parameter
  `last_seq`, the field `seq` and the frame `resync` exist in development only.
- While the thread cannot be checked, the socket stays open and each message gets a new thread and the code
  `thread_registry_unavailable`.

## Limits

| What | Limit | When it is reached |
|---|---|---|
| Characters in one message | 4000 | `422` or `INVALID_FRAME`; the text is still checked for a crisis |
| Messages in one batch | 10 | `422` |
| REST body | 1048576 bytes | `413` |
| `/chat` requests for one user | 30 a minute | `429` |
| All chat service requests for one user | 60 a minute | `429` |
| Sockets for one user | 3 | close `4429` |
| Messages on sockets for one user | 30 a minute | `RATE_LIMITED`, then `4429` |
| Other frames on one socket (`ping`, `auth`, unknown) | 120 a minute | close `4429` |
| Bytes in one socket frame | 8192 | `INVALID_FRAME` |
| Bytes in one socket frame that the server reads at all | 16384 | close `1009` |
| Quiet time of a socket | 300 seconds | close `1000` |

Each message of a batch counts like one `/chat` request, so `/chat` and `/batch` together give 30 messages a minute. A
batch itself is one request of the 60.

A message of 4000 characters can be more than 8192 bytes, for example in a script with 3 bytes for each character.
Send it with `POST /chat`.

The socket limits are settings of the operator; these are the defaults. A REST answer can carry `X-RateLimit-Limit`,
`X-RateLimit-Remaining` and `X-RateLimit-Reset`; a `429` of the limiter has `Retry-After`.
