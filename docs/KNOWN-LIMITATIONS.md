# Solace-AI Known Limitations

> **Date**: 2026-12-26 (MVP remediation, waves W0 to W5)
> **Audience**: clinicians, frontend integrators, security reviewers

This document is the canonical list of MVP scope cuts and known gaps.
Later work is collected in `docs/POST-MVP-BACKLOG.md`. What has to be true
before real users, with its state, is the launch checklist
[release/PRR.md](release/PRR.md).

---

## 1. Clinical scope

### 1.1 Not a diagnostic device

Solace-AI provides screening-grade differential diagnoses with
calibrated confidence. It is **not** a clinical decision support
system, nor an FDA-cleared device. Every recommendation must be
reviewed by a licensed clinician before any treatment decision.

### 1.2 PCL-5 deviation

The 10-item screener (max 40) replaces the standard 20-item PCL-5
(max 80). Thresholds are halved (16 / 11 / 9 vs 31 / 22 / 17). A
formal probable-PTSD determination still requires the full PCL-5
administered by a clinician. See
[CLINICAL-VALIDATION.md §1.3](CLINICAL-VALIDATION.md#13-pcl-5-ptsd--documented-deviation).

### 1.3 No published RCT

The platform has no published randomised-controlled trial. Outcomes
in this service must not be cited as evidence for AI-assisted therapy
efficacy. Planned post-MVP.

### 1.4 No FDA clearance pathway

Out of scope. Premarket notification (510(k)) requires the RCT
mentioned above plus a substantially equivalent predicate device.
Planned post-MVP.

### 1.5 Cultural adaptation

Hofstede-dimensional adaptation (individualism, power distance,
uncertainty avoidance, masculinity-femininity) was specified in the
design but not implemented. Style adaptation is currently OCEAN-only.

### 1.6 Only the US has its own crisis resources (D-29)

The access token carries the locale of the user's profile. The
orchestrator and the therapy service show the crisis resources of that
locale: in replies and in answers to refused messages, those of the rate
limit included. A token without a locale counts as en-US.

A registry has one entry per locale
(`src/solace_clinical/resources.py`). Only en-US is populated, with the US
resources (988, 741741, 911); a profile with the region US gets them in any
language (`es-US`), in English, and so do the five US territories (PR, GU,
VI, AS, MP). Any other locale gets a generic fallback:
call the local emergency number, and the Find A Helpline directory. Each
fallback that is shown counts in `solace_crisis_resources_fallback_total` and
fires the alert `CrisisResourcesLocaleFallback`
([alerting](runbooks/alerting.md#crisisresourceslocalefallback)).
What this does not do:

- `/api/v1/safety/check` and `/api/v1/safety/resources` always answer with
  the US resources. The orchestrator does not show them to the user.
- The locale is a setting of the profile. It does not say where the user
  is, and a change reaches the token at the next login or refresh. A
  profile without a region (`en`) gets the fallback, not the US numbers:
  clients always send the region.

**Do not admit a user from another country before that country has
clinician-verified resources in the registry**, also not into the pilot
cohort (D-31). The US texts and the
fallback still need the clinician's sign-off.

---

## 2. Modality and feature scope

### 2.1 No voice input

No speech recognition, voice cloning or voice-emotion analysis. The
multimodal module of personality_service is not fed by any voice input
([CLINICAL-VALIDATION.md §7](CLINICAL-VALIDATION.md#7-personality-model)).

### 2.2 No mobile / web frontend in this repo

The frontend lives in a separate repo. This backend exposes a stable
REST + WebSocket API documented in
[API-HANDOFF.md](API-HANDOFF.md).

### 2.3 Apple Sign In deferred

Google OAuth ships in MVP. Apple Sign In requires an Apple Developer
Program enrollment ($99/yr) the team chose to defer.

### 2.4 Nobody sees the stepped-care referral in the pilot chat

The therapy service sets the level of care of a treatment plan from the
PHQ-9 score and the severity that the caller states, and takes the higher
one. At level 4 (PHQ-9 of 20 or more, or SEVERE) the plan has
`referral_required` and the first message of a session recommends a
licensed clinician (D-05). In the chat this has no effect yet:

- The orchestrator starts every session with an empty context, so each
  plan stays at level 2 without a severity, and it does not show the first
  message of the therapy service to the user.
- A score or a severity that a later start states can raise the level of the
  plan, never lower it, and nothing in the product can end a referral yet,
  also not one that a wrong score has set. Nothing states a score today,
  because no part of the product collects the questionnaire. The checks for
  a worse or a better score in `treatment_planner.py` are not connected.
- The orchestrator never ends a session. A session counts on its plan when
  the user writes again after the pause that ends it (60 minutes by
  default). A session after which the user never writes again is not
  counted. The count moves no plan to its next phase.

This does not touch the crisis path: every message is screened, whatever
the level of the plan is.

### 2.5 The pilot chat closes no session by itself, and counts replies but no messages

- The pilot chat never ends a therapy or memory session by itself. What
  happens at the end of a session (summary, count on the plan) happens late
  or not at all.
- A therapy session stays 14 days in the encrypted session store (Redis), so
  that the first message after a pause can still end it. Users are not told
  this yet ([release/PRR.md](release/PRR.md)).
- The memory of the service holds the sessions that are in use, not encrypted.
  A session leaves it about 95 minutes after its last use (the pause that ends
  a session, 30 minutes more, and up to 5 minutes until the next look), once
  Redis has all of it, and at most 1024 stay. A session whose risk could not be
  stored stays until the process stops, without its messages after 14 days; a
  calm one that could not be stored stays for up to 14 days. Above 1024 sessions
  the service stores such a calm one before it goes. Only what Redis cannot take
  at that moment is lost then, up to the whole session, and a session that Redis
  itself has lost and that was last stored more than 110 minutes ago: the person
  may have deleted it. The diagnosis
  service does the same after the same time, but there every session that could
  not be stored stays as it is until the process stops.
- Beside the session, the risk of a person stays in the same store, encrypted,
  up to 14 days after its last change: its level, category codes and times, and
  the ids of the chats in which it was seen, but nothing of what the person
  wrote. It stays when they delete a chat, and goes when the account is erased.
- No memory decay runs in the pilot: every memory keeps its full strength, and
  none is archived. Decay runs only when a caller of the memory service asks for
  it (`POST /consolidate` with `apply_decay`, or `/session/end` with
  consolidation), and no service, script or schedule calls either route.
- Archival of memories is off (`MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL=false`)
  until the clinical sign-off. Setting it to `true` has no effect by itself:
  whoever turns it on has to add something that triggers decay too.
- No service publishes `session.message.received`, so the analytics reports
  count no messages. They count the replies (`session.response.generated`) and
  how long each took. The model and the number of tokens of a reply are not
  known there.
- For analytics a session begins with its first reply. It ends when the person
  gets the first reply in another chat, by the rule of the memory service: that
  is one end for each session, and the last session of a person stays open until
  they begin another one. Its length is from the first message to the last
  reply, pauses included. A chat that the person goes on with after that is not
  counted again. At the first deployment of this version the last older chat of
  each person ends without a beginning.
- These figures are for usage only. An event that the database does not take
  within 10 seconds is lost, and so is one for which a restart comes first: no
  reply and no crisis page waits for them.
- The compliance report does not assess whether the escalation protocol was
  followed. It shows the counts of crises and escalations, which nobody matches
  with each other.

### 2.6 What the diagnosis and the review flag do not do

- Nearly every diagnosis is LOW or withheld: the thresholds are provisional
  and no clinician has checked them
  ([CLINICAL-VALIDATION.md §4.6](CLINICAL-VALIDATION.md#46-from-symptoms-to-a-differential--provisional-pending-d-05-clinician-sign-off)).
- A record can carry `requires_clinical_review`, but no person is told of
  it: no service lists such records and no clinician gets a message. It is no
  alert and must not be read as one.

### 2.7 Crisis detection and paging

- The crisis word list is provisional, in English, for the United States. No
  clinician has signed it
  ([CLINICAL-VALIDATION.md §11](CLINICAL-VALIDATION.md#11-crisis-lexicon-v1-risk-fusion-and-the-crisis-path--provisional-pending-d-05-clinician-sign-off)).
- The diagnosis service pages for a general self-harm statement, also about a
  plain accident, when a message about symptoms goes to it
  ([CLINICAL-VALIDATION.md](CLINICAL-VALIDATION.md) 11.10).
- A REST chat or batch body that is not JSON, or cannot be decoded, is refused
  and recorded in the audit trail, but its text is not screened and pages
  nobody. The WebSocket does screen a frame that is no JSON, as raw text.
- A flood of pages is throttled: from about 100 new crisis pages a minute, the
  lookups of the on-call list and care team pass the request limit of
  user-service. Those pages then go to the fallback mailbox, not to the
  on-call clinicians.
- The public crisis-alert routes allow 60 requests a minute for one address
  (links) or one user (by id). A flood from very many addresses can still make
  the links answer "try again" and the pages come later. So can one address
  that keeps more than about 3,000 requests open, or that sends some hundred
  Mbit/s of bodies over 128 KB without stating their length: each step of a page
  then takes some seconds, or fails and is tried again. A clinician who signs in
  can still acknowledge by id.
- The edge (Caddy) has 1 GB in the strict setup. It carries what the limits above
  hold back, also from callers who leave without waiting. It has no limit of its
  own for the number of requests. A flood of about a thousand plain requests a
  second over some twenty HTTP/2 connections, or of several hundred a second with
  a thousand headers each, can still fill it on every public route. Only a limit
  in front of the host (the firewall of the provider or a load balancer) stops it.
  It then restarts, and chat, sign-in and the links are away for some seconds.
- While Redis is down, nobody can sign in or renew a session. The links in the
  pages work without one, but each address gets 60 of them a minute at first
  and 300 after five seconds. Behind an address that asks for more, only a
  clinician whose session is still valid can acknowledge, by id.
- Clinicians acknowledge and resolve an alert on a small page of the notification service
  (`/api/v1/notifications/crisis-alerts/sign-in`), which the mails lead to. It is all the staff
  screen that this backend has: it shows the id of the patient and no name, contact or
  transcript, and it opens no record. It cannot set up a second factor, reset a password or
  sign in with Google. It signs out after 5 minutes without a touch and after a quarter of an
  hour at the latest. Like every sign-in it does not work while Redis is down.
- Pages are mails. SMS is built but stays off (`SMS_ENABLED` stays `false`)
  until a provider is under a BAA. Push notifications are not built.
- A service that hangs within 15 seconds of its first start is restarted
  by autoheal, and no mail reports it: the alert compares two start times and
  has no first one yet.

### 2.8 Data and accounts

- The names of the techniques that a person practised are encrypted
  (`skills_practiced`, `skills_acquired`, `skills_in_progress`), and no event
  carries one.
- Of a plan, a session and a questionnaire these are stored in clear, behind the
  row rules only: the modality, phase, severity, care level, risk, the
  response to the treatment (such as deteriorating or remission), the
  questionnaire scores, the ratings of mood and alliance, the rating of a session,
  the number of sessions and how often they are, the dates, and whether a plan is
  active.
- **The events of an erased account stay in Kafka** for up to 7 days (up to 6 hours more,
  because Kafka deletes whole segments). A topic that kept them for longer gets the 7 days from
  the next service that starts; while the broker refuses that, the services try again and log
  `kafka_topic_retention_not_shortened`. An erasure removes the rows of the outbox
  (`event_outbox`) and the dead letters (`event_dead_letter`), and nothing in the topics. Two
  kinds stay in these tables: a crisis page that no clinician got yet, with the user id, and the
  events of the erasure itself. Each stays until it is sent or a person closes it, and then for up
  to 7 days more (outbox), or 30 days more when it was a dead letter. The events hold ids, levels, codes and scores in clear, no text that the person wrote
  and no name of a diagnosis or a technique. This erasure lag is part of the legal review of D-24, with that of the backups
  ([3.8](#38-backups-cover-postgres-only-and-are-as-far-away-as-their-target-d-09)).
- **An erased account leaves some rows in the live database**, on purpose (D-24):
  - the crisis records (`escalations`) and the crisis episodes (`crisis_alerts`), for the
    duty of care: level, categories and times, under a salted pseudonym in place of the
    user id. An episode that is still open goes on being paged, to the clinicians on call.
    The messages about it that are sent after the erasure leave their delivery records
    (`notifications`, `delivery_attempts`) under the same pseudonym: the number of the episode,
    a hash of the recipient, the results and the times. A page that goes out only after the last
    repeat of the erasure, 23 hours after the request, opens an episode with the user id itself,
    and nothing replaces it there or in the delivery records;
  - every consent record (`consent_records`), with the user id and, where they were noted,
    the network address and the browser;
  - the audit trail (`audit_events`), with the user id: ids and codes, no text. It also names
    each crisis page of the account, with the user id, the number of the episode and its level.
    Whoever can read both tables can therefore tell whose episode it is, and through the
    pseudonym, which is the same one, whose crisis records. The pseudonym hides the person only
    from somebody who reads the crisis tables alone;
  - the row in `users`, without email, name, phone number, picture, text about the person
    and password, the request itself (`erasure_requests`), and the mark of the personality
    service that the account was erased (`personality_erasure_tombstones`): the user id and the
    time.

  Nothing deletes these rows later: how long they may stay is part of the legal review of
  D-24 (X-06). Until then tell nobody that everything about them is gone. The logs hold the
  user id for up to 31 days ([4.2](#42-logs-loki-on-the-same-host)).
- A clinician or admin who loses the phone of the second factor needs an
  operator: a recovery code logs them in but does not move the second factor
  to a new phone
  ([clinician onboarding](runbooks/clinician-onboarding.md#a-lost-second-factor)).
- A clinician or admin cannot change their phone number in the app, on purpose: a
  stolen session must not move the SMS of a page. An operator changes it, after a
  proof of who is asking; until then the pages, which are emails, still arrive,
  and the extra SMS goes to the old number
  ([clinician onboarding](runbooks/clinician-onboarding.md#a-clinician-with-a-new-phone-number)).
- Linking a Google account asks for the password only, and the link stays when the
  second factor is not given; a sign-in with it still asks for that factor. A person
  cannot see or remove a single link yet, only all of them with a new password.
  Afterwards a Google account can be linked again only if it has the address of the
  account. One with another address (it was changed at Google since) opens a new, empty
  account instead; the person gets back in with the address of the account and the new
  password ([API](api/auth.md#a-google-account-with-another-address)). The same holds
  after an operator reset.
- The first reset by email takes the second factor off, for a user, not for a clinician
  or an admin: until then nobody knows whether the owner of the mailbox set it up. The
  person is told and can set it up again. Whoever can read the mailbox of a user gets
  in that way once, without a code. A factor that was set up after a reset, or after a
  Google account was linked, stays, also when a new password has removed that link since.
- Somebody who knows an address can lock its account for 30 minutes with wrong
  passwords, again and again, and have up to 12 mails an hour with reset links sent to
  it. They cannot use up the way back with these mails. After 10 mails in an hour, or 3
  that one network asked for, the next goes out only when the last link has died. So a
  new request may bring no mail: the newest mail in the inbox works for 30 minutes,
  after that the next request brings another. A mail that the mail service did not take
  does not count. If the service reports a failed delivery, or gives no answer, the mail
  may still arrive and its link counts, also when the mail server refused it. If it
  never comes, the next one can take 30 minutes.
- A reset lifts the lock, but does not stop the guessing. Whoever goes on sending wrong
  passwords can lock it again within seconds, also before the owner has logged in: the
  login then refuses the right password as if it was wrong. So log in at once after the
  reset; who is logged in stays logged in. If the lock was faster, ask for a new link
  and reset again. A lock ends by itself after 30 minutes; no operator command lifts a
  lock.

---

## 3. Infrastructure and operations

### 3.1 One host with docker compose

Staging is one AWS host from `infrastructure/aws-staging/solace-staging.yaml`,
running the whole stack with docker compose. No Kubernetes, no second zone, no
failover. Losing the host means a new host and a render of the secrets. The
database is on a data volume of its own, which outlives the instance; when that is
lost too, it means a restore (targets: at most 15 minutes of changes lost, service
back within 4 hours, D-09). Nothing has run on AWS yet
([release/PRR.md](release/PRR.md)).

### 3.2 Secrets: SOPS + age files, no central secret service (D-07)

Each strict environment has one encrypted file, `deploy/secrets/<env>.sops.yaml`,
and its own age key pair. The operator keeps the private key off the host and
supplies it for each render. `deploy/render_secrets.py` writes one root-only 0400
file per secret into the tmpfs `/run/secrets/<env>` and fails closed. Rotation and
re-key are manual, documented steps ([secrets runbook](runbooks/secrets.md)).
What remains:

- **A reboot needs a person.** After a reboot or a recovery of the host the tmpfs is
  empty, and no container starts until an operator supplies the key and renders
  again. The crisis path is down until then.
- **Every container can reach the instance role.** IMDSv2 runs with hop limit 2,
  because the LLM services call Bedrock with that role. The role may invoke the
  chosen Bedrock models, use Session Manager, read the code archives, write the
  results of the release gate and send host metrics. It may also **list, read and add
  backups** in the backup bucket, through its KMS key. So a service that is broken into
  can download every database backup and add objects to the place that a restore reads.
  The backups are encrypted with `BACKUP_ENCRYPTION_KEY`, which that service does not
  have, and the role can not delete a backup or shorten its lock.
- **Plaintext on the operator's workstation.** `sops edit` keeps the decrypted file in
  a temporary file while the editor is open. The commands of the runbook avoid it.
- **No access log.** Nobody records who decrypted a file. Whoever has the key can read
  every secret of that environment, and every earlier version of the file.
- **One value cannot be rotated:** `ENCRYPTION_SEARCH_HASH_SALT`. With a new one no
  stored email would be found again, so nobody could log in.
- **Three keys of user-service protect no stored data:** nothing reads
  `FERNET_FIELD_KEY` and `USER_SERVICE_FIELD_ENCRYPTION_KEY` (their removal waits for
  WS-12.13), and `FERNET_TOKEN_KEY` must only be there at the start. A leak of one
  exposes no record. Do not replace them without need all the same: a restore of an
  older backup then asks for the old value.

### 3.3 No mTLS between services

Service-to-service auth uses bearer tokens (`solace_security.service_auth`)
over plain HTTP within the docker network. Caddy-terminated TLS
covers the public boundary, and staging and production reach Postgres with verified TLS. mTLS
between services (for example with Istio) is design intent only.

### 3.4 HS256 JWT in development only

Staging and production sign user tokens with RS256 (the private key is in user-service alone) and service tokens with RS256
and one key per service, and refuse HS256 for both. A service does not start there with other settings or with a missing or
wrong key (MVP-209). `AUTH_ALGORITHM` and `AUTH_ACCEPT_LEGACY_HS256` are settings of development only. Plain development,
which has no keys, still signs both with the shared `AUTH_SECRET_KEY`; with the
generated files of `docker-compose.secrets.yml` it can check tokens as strict does (`docs/runbooks/secrets.md`).

A service key has no overlap at a rotation: the whole stack starts again with the new keys. After a leak of a service token or key,
rotate `SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>` of that service. A new `AUTH_SECRET_KEY` revokes no token there: staging and
production still ask for a value, but sign and accept nothing with it.

### 3.5 Row-level security has named exceptions

The services connect as `solace_app`, which cannot bypass row level security,
and it is forced on the tables that have a user id, with the exceptions below
(the list RLS_DEFERRED in tests/migrations/test_chain_real_pg.py). That test
fails when a table is added that names a person and has no row rules. It knows
such a table by a foreign key to the users, or by the name of a column (user,
patient, clinician, subject, actor and the like, ending in _id). A table that names
somebody in another way it does not see, so a review of a migration still has to ask.

- Written without a user context (consumers, sweeps, sign-in by token):
  `escalations`, `erasure_requests`, `notifications`, `oauth_accounts`,
  `crisis_alerts`, `risk_alert_windows`, `account_tokens`,
  `password_reset_tokens`, `event_dead_letter` and `event_outbox`, whose
  payload is encrypted.
- `audit_events`: written for everybody. The services can add rows and read
  them, but not change or delete one. `audit_logs` is its unused forerunner: no
  service writes to it.
- `clinician_patient_assignments`, which patient is in the care of which
  clinician: the access check reads it before it knows whose record is asked for.

There, the application code alone decides who sees what. The checkpoint tables
of the orchestrator graph name no person in a column, and have no row rules either.

**The times of a chat are not encrypted.** `orchestrator_threads` keeps the user id with `created_at` and `last_turn_at`,
and each checkpoint its time (`ts`) and the names of the steps that ran, so also that the crisis handler ran. What was
written is encrypted, and a checkpoint is stored under a keyed hash instead of the person. But whoever can read both tables
past the row rules, for example in a decrypted backup, can match their rows by time and so tell who had a crisis, and when.
This is accepted for the pilot, because it adds almost nothing: `crisis_alerts` in the same database names the person, the
level and the time of each crisis in clear.

### 3.6 In-memory token blacklist fallback

Staging and production use the Redis blacklist and refuse to start without
it. Outside them, a missing `REDIS_URL` gives a per-process
`InMemoryTokenBlacklist`: a revocation then does not reach other workers or
services.

### 3.7 Deployments MUST set the bare `ENVIRONMENT` var (REV-32)

Shared controls of health data (SSL to Postgres, the audit HMAC key, the ban
of development keys) read the process-wide `ENVIRONMENT`. A service is strict
when its own environment or `ENVIRONMENT` is `staging` or `production`, and the
service runtime refuses to start a strict service whose `ENVIRONMENT` is blank
or disagrees. The strict compose overlay takes `ENVIRONMENT` from the settings
file and accepts `staging` and `production` only. What remains: a process that
is started without the service runtime has no such check.

### 3.8 Backups cover Postgres only, and are as far away as their target (D-09)

Postgres is backed up continuously and encrypted (`docker-compose.backup.yml`,
[backup runbook](runbooks/backup-restore.md)). What remains:

- **Redis, Kafka and Weaviate are not backed up.** On a new host Redis has forgotten
  every revoked token, so the runbook rotates the signing key after a restore. Only
  events that had not reached Kafka are sent again from the outbox. One that Kafka had
  and no service had dealt with is lost with the host: `scripts/db/crisis_events.sql`
  lists the crisis events among them, and a person has to follow them up. Weaviate holds
  copies.
- **Weaviate may keep copies of memories that are newer than the restored time.** A restore on
  the same host leaves its volume alone, so these copies have no row in Postgres any more.
  Staging and production do not have this: they refuse to start with `WEAVIATE_ENABLED=true`.
  In development, `scripts.erase_accounts` also removes the copies of the person whom it
  erases, while Weaviate runs. No command removes only the newer ones. To clear all of them,
  stop memory-service, run `docker compose --profile vector rm -sf weaviate`, remove the volume
  whose name ends in `_weaviate_data` (`docker volume ls`, `docker volume rm`), and start both
  again. No command fills it again from Postgres; today no search reads these copies.
- **Without the bucket the backups go with the host.** On the AWS staging host the
  database is on the data volume and the local copy of the backups on the root disk.
  On another host both are on the same disk unless `BACKUP_TARGET_DIR` is on a volume
  of its own. The template also makes a backup bucket, but nothing is copied to it
  before `BACKUP_S3_URI` and `BACKUP_KMS_KEY_ID` are in the settings file, with a
  shorter `BACKUP_RETENTION_DAYS` (DEPLOY.md 6.1). The copy to a real bucket is not
  proved: it is tested with a stand-in for the AWS CLI only, and the stack does not
  exist yet (X-01).
- **An erased account stays in the encrypted backups** for up to 35 days on the host and
  about 37 days in the bucket, because S3 rounds each step up (D-24). A restore to an
  earlier time brings it back; a person has to erase it again, with
  `scripts.erase_accounts` and the list that was written before the restore. When the
  old database is lost, there is no list of the last minutes.
- **A restore to an earlier time brings back old passwords, second factors and the
  on-call list.** The runbook ends the old credentials, with the links to Google accounts,
  and corrects the list before Caddy starts. The people concerned find that the password is
  refused, and "Forgot password" helps.
- **Three things are left to a person after a restore.** No command can do them yet: suspend an account
  again that had been suspended; record a withdrawn consent again; tell a person by mail that their
  password was ended. The runbook names the accounts for the first two, and says who tells whom. It
  also says how to end a surplus assignment to a care team, once a person has decided that it is one,
  and how to put back who may register, which is of the restored time as well.
- **A consent that was withdrawn after the restored time is granted again.** The runbook
  names the people, and no command records the withdrawal for them: they have to repeat
  it in the app. Until then a crisis page can show the contact details of somebody who had
  withdrawn that consent.
- **Without `BACKUP_ENCRYPTION_KEY` no backup can be read.** The escrow for it is built
  ([Escrow](runbooks/secrets.md#escrow)), but the escrow list is empty until the owner
  names the two custodians (X-07). Until then the SOPS file and its history are the only
  copies, and nothing can be shipped to the AWS host.
- **Nobody is alerted when the monthly drill is skipped.**

### 3.9 One orchestrator, never two

Run exactly one orchestrator process: no `docker compose up --scale orchestrator-service=2`, no worker count in its command.
The lock that answers the messages of a chat one after another is in the memory of the process, and so are the open
WebSockets and what is known to be calm. With a second process two messages of one chat are answered at the same time, and a
session that is still under its crisis watch can be ended early. The Dockerfile and the compose files start one process, and
a test holds them to it, but nothing stops a person who starts a second one by hand. What has to come first is in
[POST-MVP-BACKLOG.md](POST-MVP-BACKLOG.md).

---

## 4. Observability

### 4.1 No traces

Jaeger runs in the stack, but no service sends it anything: compose gives no
service the address of the collector. Follow a request by its correlation id in
the logs.

### 4.2 Logs: Loki on the same host

With `docker-compose.observability.yml`, Alloy sends the logs of the services
to Loki, which keeps them 31 days, fewer when they need more than 6 GB, and alerts on some log lines
([alerting](runbooks/alerting.md#finding-logs)). Loki runs on the same host as
the services: when the host is lost, the logs are lost with it. Whoever
reaches Loki reads every line, user ids included.

### 4.3 No synthetic monitoring

No synthetic user monitoring. Prometheus and Alertmanager run on the host
that they watch. The stack `solace-staging-watch` mails when the heartbeat of
the host stays away or says that the alert path, a mail relay or the edge is
broken; until it is deployed and its mail is confirmed, nobody is told
([release/PRR.md](release/PRR.md)).

### 4.4 No dashboards

Dashboards are not provisioned: Grafana has the data sources and nothing else, and
at each start it may write an error line about the missing folder `dashboards` (and
those for alerting, notifiers and plugins), which means nothing.

### 4.5 Nothing warns before Redis is full

Redis has 512 MB in staging and production. There is no alert on its memory, because
no exporter is in the stack, and no limit on how many therapy sessions of one person it
keeps (14 days each). It also holds the kept risk of a person and the revoked tokens.
When it is full it is killed, and perhaps again each time that it reads its file. Those errors
are mailed (`RateLimitBackendErrors`, `TokenRevocationCheckErrors`), the way there is not.
For a small pilot there is room enough. **To do before the service grows beyond the
pilot:** an exporter with an alert on the memory, and a limit for each person. Until
then look once a month: `docker stats --no-stream`, the line of redis.

### 4.6 The log filter is a second net and knows fixed forms only

The services write codes and ids to the log, not what a person wrote. Behind that, a filter masks what looks like contact or
health data in every line. It works by form, so these stay readable, and Loki then keeps them for 31 days:

- a date as MM-DD-YYYY with hyphens (with slashes, or as YYYY-MM-DD, it is masked);
- a medical record number after an equals sign, as in `MRN=` or `?mrn=` (after a colon or a blank it is masked). No service
  has such a number, and the access lines of the services show no query;
- a US number with blanks around its dashes, as in `555 - 867 - 5309`;
- an international number glued to a word, as in `tel0044...`, and one after a plus sign and a blank in two forms: a plus
  sign, a space and eight digits, and a plus sign, a country code, a full stop and the number;
- an address whose domain has letters outside ASCII;
- a card number joined by plus signs, which reads like a sum.

No call that logs such a value is known. Whoever adds a log line keeps to codes and ids, and does not rely on the filter.

### 4.7 Everything of the host is on one disk

Postgres, Kafka, Loki, Prometheus, the images and the logs of the containers
share the data volume. Most have a cap, and the caps fit the volume. Postgres
and its WAL have none, and neither have the Kafka topics of the crises, the
erasures and the audit (`solace.safety`, `solace.users`, `solace.audit`): a cap
deletes events that nobody has read. The first two keep 7 days, whatever the
size. `solace.audit` has no limit of age either, and nothing is written to it.
Another topic from before this release has no cap, only its 7 days. When the
disk is full, no crisis is stored, Prometheus is blind although it runs, and
Docker does not start again by itself what ended. CloudWatch mails at 80, 90 and 95 percent,
and [After a full disk](runbooks/alerting.md#after-a-full-disk) has the way
back. More than 6 GB of log lines within one day pass the cap of Loki, which
keeps 24 hours at least.

---

## 5. Test coverage gaps

### 5.1 The tests with real infrastructure need Docker

The standard run (`run_suites.py --tier unit`), with the tests of the Kafka code
in `tests/solace_infrastructure`, needs no broker and no database. The tests that
start containers are in other places:

- `tests/realinfra`, `tests/migrations`, `tests/build`, `tests/solace_testing`
  and `tests/e2e` run them when Docker is there, and skip them without it. Four
  TLS cases of `tests/migrations/test_mvp_010_tls_real_pg.py` are not skipped:
  without Docker they fail.
- `tests/deploy` and `tests/bootstrap` skip theirs also with Docker, unless
  `SOLACE_RUN_DOCKER_TESTS=1` or `SOLACE_REQUIRE_REALINFRA=1` is set. Among them
  are the restore of a real Postgres and the tests of the alert rules.

`run_suites.py --tier realinfra`, which CI uses, runs the container tests of
`tests/realinfra`, `tests/migrations`, `tests/build`, `tests/deploy`,
`tests/bootstrap` and `tests/solace_testing`, and sets `SOLACE_RUN_DOCKER_TESTS`
itself. `tests/e2e` needs the whole stack and has its own tier, which CI runs only
on a manual dispatch. The release gate runs every suite. With
`SOLACE_REQUIRE_REALINFRA=1` a test fails when Docker is missing, so a run that
must prove something sets it.

### 5.2 Quarantined and known failing tests

No test is marked as an expected failure. A test in `tests/build` refuses such a
marker in a unit suite unless it is strict and names the task that ends it. The
release gate runs a marked test as if it had no marker. Known failures are entries
of the ledger (`docs/mvp/exec-state/ledger/progress.md`); `CLAUDE.md` names only
the baseline that a new failure is compared with.

### 5.3 No test against a deployed host

The end-to-end suites run on local Docker. No automated suite has hit a
deployed HTTPS address: no host exists yet. The release gate on the AWS host
([deploy runbook](runbooks/deploy.md)) has never run.

---

## 6. Data and privacy

### 6.1 Demo data is synthetic

The seed data generator creates synthetic personas plus clinically-
realistic vignettes derived from published case studies. No real
patient data is in the repo or the database.

### 6.2 No data residency commitment

The AWS staging host is in `us-east-1`. Retention and erasure are built (D-23,
D-24), but no legal review of them and no data-processing agreement with users
is recorded (X-06).

### 6.3 No Business Associate Agreement of our own with customers

The AWS BAA is accepted and recorded (`docs/mvp/OPEN-ITEMS.md`, X-02). It
covers what AWS does for this project. Solace-AI signs no BAA with a covered
entity, and no US patient data may be processed before the go-live gate
(D-31) is recorded as passed.

---

## 7. Anti-patterns left in place (technical debt)

| Pattern | Where | Why deferred |
|---------|-------|--------------|
| Hyphenated project dir name `Solace-AI/` breaks `mypy --explicit-package-bases` | repo root | rename is a multi-tooling change, scoped post-MVP |
| Pre-existing `E701` ruff violations in `severity.py` | `services/diagnosis_service/src/domain/severity.py` | one-line `if x: return y` patterns, cosmetic only |
| Pre-existing `B017 pytest.raises(Exception)` | `services/safety_service/tests/test_value_objects.py` | replace with specific exception in polish sprint |
| Pre-existing `B904` raise-from | `keyword_detector.py`, `pattern_matcher.py` and `sentiment_analyzer.py` in `services/safety_service/src/ml` | minor, one line each |

These are tracked in the backlog but do not block the demo.

---

## 8. Things that are NOT limitations

To prevent confusion:

- **The LLM route** of staging and production is Amazon Bedrock only (D-04);
  Portkey is a choice of development with synthetic data.
- **PHI encryption at rest** is wired in the services that persist clinical
  records; `tests/integration/test_phi_encryption_activation.py` holds that.
  2.8 lists what a therapy plan or session keeps in clear.
- **Crisis screening** of a chat message does not depend on the LLM: the word
  list screen and the page run first.
- **Per-hypothesis Devil's Advocate** challenges (H-07) are applied
  individually.

The older claims of this section, and what a review of 2026-07-21 found wrong
in them, are kept in §9.

---

## 9. Corrections from the 2026-07-21 review

> Added 2026-07-21. The multi-agent review (see
> [SYSTEM-REVIEW-2026-07-21.md](SYSTEM-REVIEW-2026-07-21.md) and the
> `REV-` appendix in [BUG-BACKLOG.md](BUG-BACKLOG.md)) found that two
> §8 "NOT limitations" claims above no longer hold in code. They are
> corrected here rather than edited in place, to preserve the record.
> §9 is history of 2026-07: for what holds today read §8.

- **PHI encryption at rest is NOT wired in all 8 services.**
  `configure_phi_encryption()` is called in only 6 services
  (diagnosis, memory, orchestrator, personality, safety, therapy). It
  is absent from user-service, notification-service,
  analytics-service, and config_service. Tracked as **REV-12**.
  → **RESOLVED (A.6, 2026-07-24):** the 4 "missing" services persist
  **no** ClinicalBase rows (user = own Fernet + non-ClinicalBase
  models; notification = outbox-only; analytics = ClickHouse; config =
  no PHI), so `configure_phi_encryption` there would be a no-op that
  needlessly holds the PHI master key. They are now documented
  exemptions, and the real invariant — *persists ClinicalBase ⇒ calls
  `configure_phi_encryption`* — is locked by
  `tests/integration/test_phi_encryption_activation.py`. The accurate
  §8 claim is: **PHI encryption at rest is wired in every service that
  persists ClinicalBase PHI (6/6).**
- **The audit chain is NOT exercised at runtime.** No service calls
  `configure_audit_logger`; `test_audit_chain.py` exercises the
  primitive in isolation, and the per-process `_last_hash` breaks the
  chain across restarts/replicas. Tracked as **REV-14**.
  → **PARTIALLY RESOLVED (A.6, 2026-07-24):** `configure_audit_logger`
  is now exported and the loggers rehydrate `_last_hash` from the
  durable store on startup, so the chain survives a **restart**
  (`test_audit_chain.py::TestAuditChainSurvivesRestart`). Still open to
  B.3/Phase C: cross-worker/concurrent atomic chaining (DB-side row
  lock) and per-service emission of PHI-access audit events.
- **Crisis 4-layer detection has an under-escalation gap.** Layer 1
  does run alongside ML keyword detection (C-12 holds), but a lone
  CRITICAL-tier keyword can score below the escalation threshold with
  no max-severity override. Tracked as **REV-02**.
  → **RESOLVED (A.1, 2026-07-23):** a lone Layer-1 CRITICAL keyword now
  floors the score at HIGH (max-severity clamp + active-signal-weight
  normalization) in `crisis_detector.py`.

The three §8 claims about multi-provider LLM fallback and the C-12
Layer-1 regex remain accurate; the encryption/audit/scoring claims
above are corrected, with A.1/A.6 resolution status appended.
