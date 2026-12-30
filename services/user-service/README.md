# User Service

Accounts, sign-in, second factor, consent, the care-team roster and the erasure of an account. The contract for the web and
mobile clients is [docs/api/auth.md](../../docs/api/auth.md): every route, body, error and time limit is there. This page is
for whoever changes or runs the service.

## Overview

The User Service manages user accounts, authentication, preferences, and consent for the Solace-AI platform. It is the only
issuer of user tokens: the other services verify them with its public key.

## Architecture

### Clean Architecture Layers

```
┌────────────────────────────────────────────────────────┐
│              Domain Layer (Core Business Logic)        │
│  ├── Entities (User, UserPreferences)                  │
│  ├── Value Objects (UserRole, EmailAddress, etc.)     │
│  ├── Domain Services (UserService, consent policy)     │
│  └── Domain Events                                     │
└────────────────────────────────────────────────────────┘
                          ↓
┌────────────────────────────────────────────────────────┐
│         Infrastructure Layer (External Dependencies)   │
│  ├── JWTService (Token generation/verification)        │
│  ├── PasswordService (Argon2/bcrypt hashing)          │
│  ├── MFA, OAuth and admission repositories            │
│  └── PostgresUserRepository (PII via the PHI codec)   │
└────────────────────────────────────────────────────────┘
```

### Key Components

#### Domain Layer
- **Entities**: `User`, `UserPreferences` with business rules and invariants
- **Value Objects**: `UserRole`, `AccountStatus`, `EmailAddress`, `ConsentType`, `ConsentRecord`
- **Domain Services**: `UserService`; `evaluate_consent_status` decides whether a user gave every required consent
- **Erasure**: `domain/erasure.py`, the deletion of an account in every service
- **Config**: Externalized configuration with environment variables

#### Presentation Layer
- **Sign-in**: `api_auth.py` (register, login, refresh, sessions, reauth), `oauth.py` (Google), `mfa.py` (second factor),
  `password_reset.py` (forgotten password)
- **Account and roster**: `api.py`; `internal_api.py` serves the on-call list and the care team to notification-service

#### Infrastructure Layer
- **JWTService**: JWT token generation, verification, and refresh
- **PasswordService**: Dual algorithm password hashing (Argon2id + bcrypt) with automatic migration
- **MFA, OAuth and admission repositories**: the second factor, the links to Google accounts, and who may register
- **PostgresUserRepository**: Stores user PII as AES-256-GCM ciphertext through `solace_security.phi_codec`

## Features

### User Entity
- Account lifecycle management (create, activate, suspend, erase)
- Email verification workflow
- Login attempt tracking and account lockout
- Erasure on request, in every service
- Profile updates with validation

### User Preferences
- Notification preferences (email, SMS, push)
- Privacy and data sharing settings
- Accessibility options
- Theme and language preferences

### Consent Management
- Consent records with the document version, never changed afterwards
- Audit trail for all consent actions
- Required vs. optional consents
- Consent expiry and revocation
- An event for the other services when a consent changes

### Infrastructure Services

#### Sessions and Tokens (`JWTService`, `identity_wiring.py`)
- **Tokens**: an access token (15 minutes) and a refresh token (30 days) that works once. Staging and production sign with
  RS256 only; plain development signs with HS256.
- **Sessions**: a login starts a session in Redis. It ends after 60 minutes without a refresh, and always 30 days after the
  sign-in. When it ends, its access tokens stop working at once.
- **Keys**: `/.well-known/jwks.json` gives the public keys.

#### Second Factor (`mfa.py`)
A TOTP code or one of ten recovery codes. A sign-in to an account with a second factor gives a challenge and no session until
the code is right. A clinician or an admin without a factor has to set one up first. A lost factor of a clinician or an admin
is taken off by an operator only (`scripts/reset_mfa.py`).

#### Password Security (PasswordService)
- **Argon2id Hashing**: Memory-hard algorithm (64MB, time_cost=2) for new passwords
- **bcrypt Support**: Legacy password verification for gradual migration
- **Automatic Migration**: Returns new Argon2 hash when bcrypt password verified
- **Algorithm Detection**: Automatic hash format detection
- **Rehash Checking**: Identifies passwords needing migration

**Usage Example:**
```python
from src.infrastructure import create_password_service

password_service = create_password_service()

# Hash new password (uses Argon2id)
password_hash = password_service.hash_password("SecurePassword123!")

# Verify password with automatic migration
result = password_service.verify_password("SecurePassword123!", password_hash)
if result.is_valid and result.needs_rehash:
    # Update user's password hash with new_hash for migration
    user.password_hash = result.new_hash
```

#### Links in Mails (verification, account setup, forgotten password)
Each link carries a random token that works once, and only its sha256 is stored. A newer link for a forgotten password ends the
older ones.

| Link | Lifetime | Where |
|---|---|---|
| Verify the address | 24 hours | `account_tokens`, `domain/service.py` |
| Set the first password of a clinician | 72 hours | `account_tokens`, `domain/service.py` |
| Forgotten password | 30 minutes | `password_reset_tokens`, `password_reset.py` |

A reset proves the mailbox: it verifies the address, lifts a lockout, ends every session and removes the links to Google
accounts. It starts no session. When it keeps or removes a second factor is in
[docs/api/auth.md](../../docs/api/auth.md).

`TokenService` (`infrastructure/token_service.py`) is older code: `main.py` still builds it, which is why `FERNET_TOKEN_KEY` has to
be there, but no route uses its tokens. Its removal waits for WS-12.13.

#### User PII at Rest (`solace_security.phi_codec`)
- **Encrypted columns**: `users.email`, `display_name`, `phone_number` and `bio` are AES-256-GCM ciphertext. Each value
  is bound to its column and to the row's `id`, so it cannot be copied to another column or user.
- **Finding an email**: `users.email_hash` is an HMAC blind index of the trimmed, lowercase address. A unique index on
  it allows one account per address.
- **No plaintext fallback**: without a valid key nothing is written. A value that cannot be decrypted raises
  `PHIDecryptError` and logs `user_pii_unreadable` with the user id and the field.
- **Crisis roster**: one unreadable clinician is left out of the roster and the care team, with that ERROR log. If none
  can be read, the call fails; an empty list always means that nobody is on call.
- **Not encrypted**: `password_hash` (a one-way hash), `avatar_url`, `timezone`, `locale`, the role and the flags.

`infrastructure/encryption_service.py` (Fernet) is **not** used to store anything. The service reads neither
`FERNET_FIELD_KEY` nor `USER_SERVICE_FIELD_ENCRYPTION_KEY`.

**Key rotation:** set a new `ENCRYPTION_MASTER_KEY` with a new `ENCRYPTION_KEY_ID` and move the old pair into
`ENCRYPTION_RETIRED_KEYS_JSON`. A row of `users` moves to the new key with its next profile change or its erasure, and
`users.encryption_key_id` names the one key of all four columns. The secret of a second factor is sealed with the same key
(`user_mfa_factors.encryption_key_id`) and moves only when the factor is taken off (`scripts/reset_mfa.py`) and set up
again: a confirmed factor is never replaced. Without its key that person cannot pass the second factor, clinicians included. So a
retired key stays as long as a row of either table has its id. The other services and the backups use the same key as well: see the
[secrets runbook](../../docs/runbooks/secrets.md) before you remove one.

**Never change `ENCRYPTION_SEARCH_HASH_SALT` once there are accounts.** Every stored `email_hash` would stop matching:
nobody could log in, and every address could register a second time.

**Older development databases:** there is no backfill. A row without `email_hash` cannot log in, so recreate the volume
(`docker compose down -v`).

## Business Rules

### User Account
1. Email must be unique and verified before activation
2. Accounts lock for 30 minutes after 5 failed login attempts
3. A password has at least 8 characters, with an upper-case letter, a lower-case letter and a digit
   (`validate_password_strength`; no setting changes this)
4. Status transitions follow strict lifecycle
5. A deleted account is erased, not hidden, here and in the other services, and the erasure is repeated after 1 hour
   and after 23 hours for what was stored meanwhile. On purpose these stay (D-24): the consent records, the audit trail, the row
   in `users` without the personal data, and the crisis records and episodes of the safety and notification services under a
   pseudonym, which the audit trail still ties to the account, and a few marks of the erasure itself
   ([docs/KNOWN-LIMITATIONS.md](../../docs/KNOWN-LIMITATIONS.md) 2.8). A clinician on call cannot delete the account

### Consent
1. Five are required for chat, at the current document version: `terms_of_service`, `privacy_policy`, `data_processing`,
   `ai_companion_disclosure` and `age_18_or_older` (the person states that they are 18 or older; no birth date is stored). Only the latest record of each counts. A grant of another version is refused with
   `CONSENT_VERSION_MISMATCH`, and the message names the current version
2. HIPAA consents require audit metadata (IP, user agent)
3. Consent records are immutable (new record for changes)
4. Users can revoke consent at any time. Revoking a required one ends all their sessions; they can log in and consent
   again
5. An access token carries the state of its time of issue, so a client refreshes its token after a grant

## Running Tests

From the root of the repository, with the environment that `scripts/cloud/setup.sh` makes:

```bash
export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
.venv/bin/python -m pytest services/user-service/tests -o "addopts=" -p no:logging -q
```

## Environment Variables

[deploy/env/env-contract.yaml](../../deploy/env/env-contract.yaml) has every variable with its default, and says which ones staging
and production require. The most important ones:

### Database, Redis and Kafka
The shared runtime reads these, and the service has no settings of its own for them.
- `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DATABASE`, `POSTGRES_USER`, `POSTGRES_PASSWORD`: the database
- `POSTGRES_SSL_MODE`, `POSTGRES_SSL_ROOT_CERT`: TLS to it; staging and production use `verify-full`
- `REDIS_URL`: sessions, revoked tokens and rate limits. Staging and production refuse to start without it
- `KAFKA_BOOTSTRAP_SERVERS`: the broker of the event plane

### Mail and links
- `USER_SERVICE_FRONTEND_URL`: base of the links in the mails (default: http://localhost:3000). Staging and production refuse to
  start with a local address or without https
- `SERVICE_NOTIFICATION_SERVICE_URL`: notification-service, which sends the mails

### Google sign-in
Off unless the client id and the client secret are both set.
- `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, `GOOGLE_OAUTH_REDIRECT_URI`: the client at Google
- `OAUTH_ALLOWED_REDIRECT_ORIGINS`: where the start of the sign-in may return to

### Security
- `AUTH_PRIVATE_KEY_PEM`: the RS256 key that signs the user tokens (staging and production)
- `USER_SERVICE_JWT_SECRET_KEY`, `SECURITY_JWT_SECRET`: HS256 key of development (min 32 chars). The service does not start without
  them; staging and production sign nothing with it
- `USER_SERVICE_ACCESS_TOKEN_EXPIRE_MINUTES`: Access token expiry in minutes (default: 15)
- `USER_SERVICE_REFRESH_TOKEN_EXPIRE_DAYS`: Refresh token expiry in days (default: 30)
- `FERNET_TOKEN_KEY`: Fernet key of the unused token service (still required, 32-byte base64)
- `ENCRYPTION_MASTER_KEY`: AES-256 master key for user PII (required: 64 hex characters or `base64:` and 32 bytes)
- `ENCRYPTION_KEY_ID`: Id of that key, stored with every value (default: k1)
- `ENCRYPTION_SEARCH_HASH_SALT`: Salt of the email blind index (required in staging and production, at least 16 bytes;
  never change it)
- `ENCRYPTION_RETIRED_KEYS_JSON`: Old keys as `{key_id: master_key}`, for decryption only (optional)
- `SECURITY_MAX_LOGIN_ATTEMPTS`: Max login attempts (default: 5)
- `SECURITY_LOCKOUT_DURATION_MINUTES`: How long the lock lasts (default: 30)

**Generating Encryption Keys:**
```python
from cryptography.fernet import Fernet

# Generate the HS256 key of development (save to USER_SERVICE_JWT_SECRET_KEY and SECURITY_JWT_SECRET)
import secrets
jwt_secret = secrets.token_urlsafe(32)

# Generate the token service's key (save to FERNET_TOKEN_KEY)
token_key = Fernet.generate_key()

# Generate the PII master key and the blind index salt (save to ENCRYPTION_MASTER_KEY and ENCRYPTION_SEARCH_HASH_SALT)
master_key = secrets.token_hex(32)
search_salt = secrets.token_urlsafe(32)
```

### Consent
- `USER_SERVICE_CONSENT_DOCUMENT_VERSION`: Current version of the consent documents, `X.Y` or `X.Y.Z` (default: 1.0).
  A new version asks every user again

### Registration
- `REGISTRATION_ADMISSION`: Who may register: `open` (default) or `list`, only an address that an operator admitted with
  `scripts.admissions`. Staging and production refuse to start with `open`

## Domain Events

Two events leave the service, on the topic `solace.users`, through the outbox:

- `user.deleted` - The account is erased, stored in the same transaction as the erasure. Every service erases its data, but for what
  D-24 keeps (rule 5 of the account), and answers with an event of its own
- `user.consent_changed` - A consent was granted or revoked: type and action only. If it cannot be stored, a log line says so and the
  consent stands

`events.py` has models for more events (a created account, a login and others). Nothing publishes them: do not wait for one.
Sign-ins, refusals and lockouts are in the audit trail (`audit_events`) instead.

## Compliance

- **Audit**: every sign-in, refusal, consent and access to a profile writes an audit row, with ids and codes only; a consent record
  also has the network address and the browser
- **Erasure**: on request, over every service, but not of everything. The consent records, the audit trail and the scrubbed row in
  `users` stay in the live database, and so do the crisis records and episodes, under a pseudonym (D-24; the legal review X-06 is
  open, and no end date is set). The pseudonym is no anonymity: the audit trail still ties each paged
  episode to the account. What stays, also in Kafka and the backups, is in
  [docs/KNOWN-LIMITATIONS.md](../../docs/KNOWN-LIMITATIONS.md) 2.8 and 3.8
- **Consent**: versioned and revocable; chat needs the five required ones

## License

Copyright © 2025 Solace-AI. All rights reserved.
