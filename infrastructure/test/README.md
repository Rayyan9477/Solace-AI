# Test-only images

Images under `infrastructure/test/` exist for tests and E2E stacks only. They are never referenced by
`docker-compose.yml` or `docker-compose.prod.yml`.

## fake-llm

Standard-library LLM test double. Build context: `infrastructure/test/fake-llm`. Port from `FAKE_LLM_PORT` (default 8080).

- `POST /v1/chat/completions`: OpenAI `chat.completion` shape.
- `POST /model/{model_id}/converse`: bedrock-runtime Converse shape (SigV4 headers are ignored and never recorded).
- `POST /__control/scenario {mode, match?, content?}`: modes `ok`, `echo`, `error`, `timeout`, `crisis_intent`, `reply`,
  `cut` (half a reply, `max_tokens`), `filtered` (half a reply, `content_filtered`), `refused` (no text, `content_filtered`).
  `match` scopes a scenario to requests whose last user message contains it (case-insensitive).
- `POST /__control/reset`, `GET /__control/requests`, `GET /health`.
- A reply is never longer than the request allows: one word counts as one token, and what does not fit is cut (`max_tokens`).
- Converse refuses what the present Anthropic models refuse, with a 400 `ValidationException`: `temperature`, `topP` and
  `top_k`, an effort level that does not exist, and every field that is unknown.
- `GET /__control/requests` also holds the `inferenceConfig` and `additionalModelRequestFields` of a Converse request.
- `FAKE_LLM_TIMEOUT_SECONDS` (default 65) controls the `timeout` mode sleep.

Dev-profile stacks reach the Converse route with `LLM_PROVIDER=bedrock` and `BEDROCK_ENDPOINT_URL=http://fake-llm:8080`.

## stub-oidc

Stand-in for Google sign-in (OpenID Connect). Build context: repository root. Port 8090, internal to the stack:
`/__control/identity` has no authentication, so no port is published.

- `POST /__control/identity {sub, email, email_verified}`: who the next `/authorize` signs in (none at start).
- `GET /authorize`: 302 to `redirect_uri` with `code` and `state`; PKCE S256 and `nonce` are optional. 400, never a
  redirect, for an unregistered `redirect_uri` (exact match) or a `scope` without `openid` or with a scope other than
  `openid`, `email` and `profile`.
- `POST /token` (`authorization_code`, `client_secret` in the form): an RS256 `id_token`, with `email` and
  `email_verified` only when the scope had `email`. Codes are single use and live 60 seconds; `redirect_uri` and the
  PKCE verifier are checked.
- `GET /jwks`, `GET /.well-known/openid-configuration`. The signing key is new at every start.
- Settings, all required: `STUB_OIDC_ISSUER`, `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET(_FILE)`,
  `STUB_OIDC_REDIRECT_URIS` (the registered callbacks, separated by spaces).

A full sign-in runs against it: user-service reads the `GOOGLE_OAUTH_*_URL` variables of `docker-compose.test.yml`, and
`google_sign_in` in `src/solace_testing/e2e.py` goes the browser's way (`tests/e2e/test_w3_consent_oauth.py`).
