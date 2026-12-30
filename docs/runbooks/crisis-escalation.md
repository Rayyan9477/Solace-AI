# Runbook: crisis escalation

notification-service turns a HIGH or CRITICAL detection into an email page to a clinician and repeats it until somebody acknowledges it. This runbook explains what it does by itself and what a person must do.

- Alerts about this path: [alerting.md](alerting.md). Accounts, on-call list and backups: [clinician-onboarding.md](clinician-onboarding.md).
- **Pages are emails.** A clinician on call must have mail notifications on, also at night. When `SMS_ENABLED` is `true`, every clinician with a phone number on record also gets an SMS beside the mail of a CRITICAL page and of its re-pages. HIGH pages, updates and the fallback mailbox have no SMS.
- The SMS only says that there is a page: `[Solace CRISIS CRITICAL] ref 1a2b3c4d - check email and acknowledge`. The link is in the mail. An SMS does not count as a delivered page: when the mail fails, the page stays pending, also when the provider took the SMS. The mail is then tried again without an end, the SMS only while it certainly did not go out (no connection, a 4xx or a 503 of the provider). After a late or lost answer or another server error nobody knows, so it is repeated twice at most: in the next sweep and once more after at least 3 minutes (then the log line `crisis_sms_not_repeated`). A clinician who has the SMS and no mail phones an operator, who finds the open alert by its reference ([Acknowledging a crisis alert](#acknowledging-a-crisis-alert)).
- A page shows the level, category codes, the detection time and a short reference (`ref 1a2b3c4d`). The patient is named only with crisis-contact consent. Never copy a page, a link or a patient's details into a ticket or a chat; use the reference.

**An open alert means that a person in danger may be waiting. Reach a clinician by phone first, then look for the cause.**

## Episode lifecycle

All detections about one user are one episode, as long as each comes within `NOTIFICATION_ALERT_COALESCE_SECONDS` (15 minutes) of the one before.

| Status | Meaning | What a new detection does |
|---|---|---|
| `open` | Nobody has acknowledged it. | Same or lower level: nothing is sent. Higher level: a new page. Any level, when all re-pages are used up and the last page is older than the window: a new page, and the re-pages start again. |
| `acknowledged` | Somebody took it over. | Same or lower level: one update per window, counted anew from each acknowledgement of a rise, to who acknowledged it, or to the clinicians of the first page if that is unknown (after a link or an admin's acknowledgement, until a clinician acknowledges by id). Higher level: the episode is `open` again, with a new page and new re-pages. |
| `resolved` | Finished. | A new episode with its own page. The same event again sends nothing. |

After the window, a new detection starts a new episode, also when the old one is still open.

Who gets a page:

1. The clinicians assigned to the patient (the care team). A patient without any: the primary clinicians on call.
2. When none of those mails is accepted: the primary clinicians on call who were not tried yet, and the fallback mailbox.
3. The backups at once, together with the fallback mailbox, when there is no primary clinician left to try. When the care team and the primaries on call were tried and all failed, the backups are added about 15 seconds later.

**Nobody is paged about themselves.** A clinician can chat like any other person. When a crisis is about them, the service leaves them out of every step above, of re-pages, updates and monitoring summaries, and goes to the next step at once. It cannot see two cases:

- The fallback mailbox belongs to no account. If the person can read it, they see the page. Choose a mailbox that more than one person reads.
- A clinician who chats with a second account is another person for the service, and can be paged about themselves. Whoever does that must not be on call alone: keep a second primary or a backup on call.

A page for a rise after an acknowledgement also goes to who acknowledged (if known) and, for CRITICAL, to the primaries on call.

**The primary on call is not paged when a care-team mailbox accepted the first page.** If that clinician is off duty, the person on call does not know. Re-pages go to the backups and the fallback mailbox, not to the primary. This is an open point of decision D-06. Until it is decided, whoever watches the fallback mailbox phones the primary on call at the first re-page, after [the check that they are not the patient](#who-reads-the-fallback-mailbox).

## Acknowledging a crisis alert

1. Open the link in the newest page and check the level.
2. Press **Acknowledge the alert**. Opening the link alone acknowledges nothing.
3. Open the second link in the mail, **Sign in**: `https://api.<DOMAIN>/api/v1/notifications/crisis-alerts/sign-in#<alert id>`. Give your email, password and second factor. Check the level and press **Acknowledge at level ...**. **The link alone does not open the patient record**, because it does not say who used it, unless the patient is assigned to you. If this page does not load, send [the request yourself](#when-the-sign-in-page-does-not-load) (`.../acknowledge`).
4. You now see the id of the patient. Open the patient record with it and act.

- With a login at hand, leave out the link and start with step 3. It acknowledges the alert too.
- **The sign-in page** says in words what went wrong. When it says "Treat the alert as not acknowledged", press again: that does no harm. It signs you out after 5 minutes without a touch and when you close or reload it. Sign in and press **Take over in my name** to see the patient id again. When you open its address again, also in the same tab, it asks for the alert anew. When it says "This can be old", it got no answer: do what the alert says below that. When you go on with something else before an answer is there, a dark line at the bottom says it: **"Alert ...: The alert is not acknowledged by you"** means that you have to go back to that alert.
- An alert that is not in the list there can be resolved, have another id, be about you, or have been acknowledged a moment ago. Compare the id with the mail, choose the level that the mail shows, and press **Acknowledge**: the answer says which it is.
- Step 3 records your name on the alert: the first clinician who does it gets the access, for 72 hours from the first acknowledgement (by link, by an admin or by id). It sends no page. If there was an update after the link was used, you now get it too. Do it before anybody resolves the alert.
- **After a rise, do step 3 again, with the new level, also when you did it before.** The alert is open again and needs a new acknowledgement. When that comes by link or by an admin, the alert names nobody any more: your access to the record ends, and the updates no longer go to you, until you do step 3 again. When another clinician does step 3 before you, the access is theirs.
- If the record is closed to you, first do step 3 again. If that is accepted and the record stays closed, another clinician was first: ask them, or have the patient assigned to you.
- An admin's acknowledgement ends the re-pages and is in the audit trail with the admin's id, but it opens no record and puts no name on the alert: a clinician still has to do step 3. An admin acknowledges only when a clinician who cannot do step 3 has confirmed that they take over, and a second clinician knows of the alert: the service cannot see here that the patient is that clinician ([Who reads the fallback mailbox](#who-reads-the-fallback-mailbox)). After a link it changes nothing. After a rise it takes off the name of the clinician who had the alert before: tell that clinician to do step 3 again.
- A link works for **24 hours** and can acknowledge once. Every recipient has their own link, but the alert does not show who used it. Do not forward it. The service deletes a link 7 days after it was used or expired. The audit trail keeps the acknowledgement.
- **An alert about yourself is for somebody else.** You get no page and no link about it, the list does not show it, and to acknowledge or resolve it by id is refused with HTTP 403 `OWN_ALERT`, also for an admin. If such a page reaches you all the same, do not use its link: phone a colleague. If somebody phones you to hand it over, say that it is about you.
- **A confirmation can be refused** (HTTP 409): the level rose after the form was opened. The alert is still open. Check the level on the page and confirm again.
- "Link not valid" means that nothing was acknowledged. Use the link in the newest page.
- "Try again" means that the service did not answer. Treat the alert as not acknowledged.
- "Too many requests" (HTTP 429) means that there were more than 60 requests with links in a minute from your network. The alert is not acknowledged. Sign in and do step 3: it has a limit of its own for each person. It also works while somebody floods the links and they answer "try again". While Redis is down nobody can sign in, so the links have a higher limit then: 300 a minute, five seconds after Redis failed. If they still answer 429, use a session that is already open, ask from another network, or wait a minute.
- The mails to the fallback mailbox have a link too. It ends the re-pages and does not know who asks, so it also works for the patient. Use it only as in [Who reads the fallback mailbox](#who-reads-the-fallback-mailbox).

The sign-in page sends these requests with a clinician or admin login (`Authorization: Bearer <token>`). All three need a second factor: without one the answer is HTTP 403 `MFA_REQUIRED`. Then sign in again with your second factor ([clinician-onboarding.md](clinician-onboarding.md)), or acknowledge with the link meanwhile, which needs no login.

| Task | Request | Through Caddy |
|---|---|---|
| Acknowledge | `POST /api/v1/notifications/crisis-alerts/{alert_id}/acknowledge` | yes |
| Resolve | `POST /api/v1/notifications/crisis-alerts/{alert_id}/resolve` | yes |
| List | `GET /api/v1/notifications/crisis-alerts?status=open` | yes |

Send the level that you saw with the acknowledgement, as `{"level": "HIGH"}` or `{"level": "CRITICAL"}`. If the alert is at another level, open or acknowledged by link only, nothing is acknowledged: the answer is HTTP 409 `ALERT_LEVEL_CHANGED` with the current level. Check the patient again, then send that level. A request without `level` still acknowledges, whatever the level is by then. A level that cannot be read is refused with HTTP 422.

The answer to an acknowledgement by id holds the `user_id` of the patient, also when the page names nobody and also after a link, if you are the clinician whose name is on the alert. With it you find the record. It is empty for an admin and for a clinician who came second.

**To resolve an alert ends every page and update about it**, so it closes only what somebody has seen. On the sign-in page, press **Resolve the alert** and confirm; after another crisis the page first asks you to look at the patient. With a request, send the level here too. A refusal changes nothing, and its `message` says what to do:

| Answer (HTTP 409) | Meaning | What to do |
|---|---|---|
| `ALERT_LEVEL_CHANGED` | The alert is at another level than you sent. | Check the patient. If the alert is open, acknowledge it at the level in the answer. Then resolve it with that level. |
| `ALERT_NEWER_CRISIS`, `crisis_at` is empty | The alert is open, and nobody has acknowledged its latest crisis. | Check the patient, acknowledge the alert at the level in the answer, then resolve it. |
| `ALERT_NEWER_CRISIS` with a `crisis_at` | There was another crisis at the same level after the acknowledgement. | Check the patient, then resolve again with that time, as `{"level": "HIGH", "crisis_at": "<time from the answer>"}`. |

An older client that sends no level gets the same refusals for a crisis that nobody acknowledged.

**The account of the patient is closed.** A person can delete their account while the alert is open. The alert stays open and is paged again, under another `user_id`, and the page says that the account was closed or is not found. This is not a refusal of consent, and it can be a sign of danger. No record can be opened any more. Look for an earlier page with the same reference: it can hold the name and the contact, if the person had consented. Ask who had that page, by phone. If nobody has a contact, tell the clinical lead, then acknowledge the alert.

Without the list, an operator finds the open alerts, oldest first, as below. For every `docker compose` command, first do [Set up](alerting.md#set-up) in alerting.md.

```bash
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup open-alerts --operator "<your login>"
```

The command writes one row into the audit trail for each patient it shows, with your login, before it prints. Give your own work login, such as `j.doe`: no full name and no address. When the trail cannot be written it prints nothing and says why. Try again; if a person may be in danger, add `--emergency`: it then prints all the same. If its last line says that rows are missing, write your name, the time and the alert ids into the incident record.

The reference in a page is the first 8 characters of `alert_id`. A page about a patient without crisis-contact consent names nobody, so a clinician who has only used the link may need the `user_id` from here to find the record: give it by phone. Who acknowledges by id gets it in the answer. `page_count` 0 means that no clinician has had any page yet.

### When the sign-in page does not load

Do the same steps in a terminal (bash, with `curl` and `python3`). Copy the whole block, change the first four values, and answer what it asks for. The app gives a new code every 30 seconds, and each code works once. For a recovery code write `recovery_code` in place of `code`.

```bash
(
API="https://api.<DOMAIN>"
ALERT="<alert id>"
LEVEL="CRITICAL"   # as in the mail: CRITICAL or HIGH
EMAIL="<your email>"
json() { python3 -c 'import json, sys; print(json.dumps(dict(zip(sys.argv[1:], sys.stdin.read().split("\n")))))' "$@"; }
field() { python3 -c 'import json, sys; print(json.load(sys.stdin).get(sys.argv[1], ""))' "$1"; }
post() { curl -sS "$API$1" -H "Content-Type: application/json" --data-binary @-; }
read -rsp "Password: " PASSWORD; echo
STEP=$(printf '%s\n%s' "$EMAIL" "$PASSWORD" | json email password | post /api/v1/auth/login | field mfa_token)
read -rp "Code: " CODE
TOKEN=$(printf '%s\n%s' "$STEP" "$CODE" | json mfa_token code | post /api/v1/auth/mfa/verify | field access_token)
curl -sS "$API/api/v1/notifications/crisis-alerts/$ALERT/acknowledge" -H "Content-Type: application/json" \
  -d "{\"level\": \"$LEVEL\"}" -H @<(printf 'Authorization: Bearer %s' "$TOKEN"); echo
)
```

- The last line has `"status":"acknowledged"`: it is done. `user_id` is the id of the patient. Open the record.
- The last line has `Token is invalid`, `Invalid` or `Missing authentication credentials`: the sign-in did not work. Run the block again, with the next code.
- Another answer with a `code`: see the tables above.
- An error of `curl`, or no answer: the service is away. Treat the alert as not acknowledged, use the link in the mail, and phone the backup.

## Re-paging and the fallback mailbox

- An alert that is still open `NOTIFICATION_REPAGE_AFTER_SECONDS` (15 minutes) after its last page is sent again, at most `NOTIFICATION_MAX_REPAGES` (3) times. The service looks every 30 seconds.
- A re-page goes to **every backup on call and the fallback mailbox**. The subject ends with `(re-page 1)`, `(re-page 2)` and so on.
- If no backup is on call, or the on-call list cannot be read, only the fallback mailbox gets it, and [CrisisAlertDeliveryFailed](alerting.md#crisisalertdeliveryfailed) fires. Keep one backup on call at all times.
- A re-page that only the fallback mailbox accepted counts as sent if a clinician had the page before it. If not, the service keeps trying the clinicians as well.
- **A re-page that reached nobody is not lost.** The service tries it again until a backup or the fallback mailbox accepts it. These tries go to every backup on call, the fallback mailbox and also the clinicians under [Episode lifecycle](#episode-lifecycle). Those clinicians get an ordinary page, without `(re-page N)`, also when they already had one. A try uses up no further re-page.
- A mail outage does use up re-pages: each one counts when it is due, whether or not it arrives. After an outage of 45 minutes or more, everybody gets one last mail when mail works again, and then the service is silent. So `(re-page 3)` can be the first mail about an alert.
- Once a clinician who had the page acknowledges, a waiting re-page is not sent any more.
- **After the last re-page the service is silent** until a new detection comes. The alert stays open, and [CrisisAlertsUnacknowledged](alerting.md#crisisalertsunacknowledged) keeps firing.

### Who reads the fallback mailbox

**A person must read the fallback mailbox at all hours.** For every mail in it:

1. Check whom you are about to phone. The primary on call can be the patient: the service then leaves them out and sends the page to this mailbox at once, and the page does not say so. When the page names a clinician as the patient, never hand the alert to them: phone the backup or the clinical lead, and say whom the alert is about.
2. Phone the primary on call, then the backup, then the clinical lead, without the person from step 1, until one of them takes the alert over.
3. Ask them to acknowledge the alert by its id, with their own login, while you are on the phone. The service then refuses the person it is about. If the answer is `OWN_ALERT`, that person is the patient, and the alert is still open: phone the backup or the clinical lead. Who cannot sign in uses the link in a page that they got themselves; the patient gets none. Use the link in the mailbox only when a clinician cannot sign in and has no such page, and a second clinician has confirmed that they know of the alert too.
4. `(re-page 3)` is the last mail about this alert. Do not leave it before a clinician has confirmed.

An accepted mail is not a read mail: a mailbox can bounce it later. Only an acknowledgement ends the re-pages.

## When delivery fails (DLQ and re-drive)

**The mail fails.** The page stays pending. The service tries again every 15 seconds for the first 5 minutes and then about every 3 minutes, without an end, until a clinician has it or the alert is resolved. A re-page waits for a backup or the fallback mailbox instead, and stops at the acknowledgement (see [Re-paging](#re-paging-and-the-fallback-mailbox)). Nothing has to be sent by hand. Check the relay as described under [CrisisAlertDeliveryFailed](alerting.md#crisisalertdeliveryfailed), and phone a clinician meanwhile, but not the patient: see [Who reads the fallback mailbox](#who-reads-the-fallback-mailbox).

**The event cannot be handled**, for example because of a database error. The consumer tries it 5 times and then stores it in `event_dead_letter`. notification-service handles it again by itself (the re-drive), first within about a minute and then with growing pauses of up to an hour. The page goes out as soon as it works. After 10 failed re-drives, or at once for an event that it cannot read, the row is parked: it is not tried again. [DLQUnresolved](alerting.md#dlqunresolved) fires while a row is unresolved, parked or not.

```bash
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup dead-letters --operator "<your login>"
```

It leaves the same rows in the audit trail as the list of the open alerts, and takes `--emergency` too. `consumer_group` says who gave up: `solace-group-notifications` is notification-service itself, and `outbox:<service>` a service that could not send the event ([The event was never sent](#the-event-was-never-sent)). For a row of `solace-group-notifications`:

- `is_retriable` is `t`: fix the cause; the row is handled at its next turn.
- `is_retriable` is `f` (parked): assume a crisis that nobody was told about. Give the user id to the on-call clinician by phone. Then [settle the row](#settle-a-parked-dead-letter): while it is there, another dead letter of the group raises no new alert. Never delete it.
- Do not print `original_event` or `raw_payload`: they can hold what the patient wrote.

### Settle a parked dead letter

These commands cover every consumer group. They show ids, codes and times only, never what an event says, and each patient that they show and each row that they change gets a row in the audit trail with your login. Without the trail they do nothing.

```bash
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.dead_letters list --operator "<your login>"
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.dead_letters send-again --group solace-group-notifications --operator "<your login>"
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.dead_letters send-again --id <id> --operator "<your login>" --confirm
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.dead_letters close --id <id> --reason by-hand --operator "<your login>" --confirm
```

- `--id` can be repeated. `--group` takes every parked row of a group, at most 200 in one run. Without `--confirm` nothing changes: look at the column `result` first.
- **`send-again`** gives the row back to its service, which handles it within about a minute. Repair the cause first, or the row is parked again after 10 more tries. An event that could not be read (`parked_because` is `event cannot be read` or `unknown event type`) needs a release that can read it. The first page about an old crisis is late: compare `Detected at`.
- **A crisis event is held back when a page for its episode reached a clinician** (`page_went_out` is `t`): a second page would send them to a case that they have. If you are not sure that they took the person over, phone them: nothing else makes sure. `--although-paged` is no second page: notification-service gets the event once more, never pages a turn that has an alert already, and seldom pages an open episode again. `f` means that no page at this level arrived: phone first, then send it again.
- **For a row whose `result` has `pages nobody`, nobody is paged when you send it again. Phone the clinician.** With `the clinician who took over gets an update`, a clinician has acknowledged the alert already and gets at most a mail with an update: phone them all the same. A row of `solace-group-notifications` whose turn has an alert already is held back in any case, because sending it again does nothing: once a clinician has the person, close it with `by-hand`, or with `paged` when `page_went_out` is `t`.
- **`close`** ends the alert for good and sends nothing. The reasons: `by-hand`, the work is done: for a crisis, a clinician has taken the person over; `paged`, a page for the episode went out; `not-needed`, nobody misses the event. A crisis without a page, an event that nobody can read, and a `user.deleted` or `user.erasure.completed` close with `by-hand` only. For `user.deleted` that means that the service of the group has erased the person: sending it again is the way to get there.
- A closed row is deleted after 30 days, with its content. An open one stays, also when the account is erased, if it is a crisis.

### The event was never sent

A service stores its crisis event in its outbox and sends it to Kafka from there. While Kafka is down or the topic is missing, notification-service knows nothing about it: **no alert is open, nobody is paged, and the list of the open alerts is empty.** The same is true for an event that is in Kafka while notification-service is stopped or stands still. An unsent event waits in `event_outbox` first ([CrisisOutboxBacklog](alerting.md#crisisoutboxbacklog)). After about 10 failed tries, a few minutes, it is a dead letter of the group `outbox:<service>` ([DLQUnresolved](alerting.md#dlqunresolved)), and later goes back into the outbox by itself. So look at both lists, `dead-letters` above and this one:

```bash
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup unsent-events --operator "<your login>"
```

- `status` `PUBLISHED` does not mean done: the event is in Kafka and notification-service has not handled it, so nobody is paged. The service was stopped, or it stands still ([CrisisConsumerStalled](alerting.md#crisisconsumerstalled)). With any other status the event is not in Kafka yet.
- **Phone the on-call clinical lead and give the user id of every row** of `unsent-events`, and of every `outbox:` row of `dead-letters`, without waiting for the repair. A row of `unsent-events` that is only a few seconds old is on its way: look again after half a minute.
- The page goes out by itself when Kafka and notification-service work again, late. Nothing has to be sent by hand. Never delete a row.
- The same turn can have a row of more than one service. It is one person.
- **An empty list is no proof** while the database is down, or after it was: a service then holds the event in memory only. The last line of an empty answer says where the command looked. For what it cannot see, do step 6 of [CrisisEventPublishFailures](alerting.md#crisiseventpublishfailures).

### Restarts, outages and old crises

**After a restart** the service sends what was pending or due at once. A mail that was cut off by the restart can arrive twice. The same can happen when two copies of the service run.

**A mail can also arrive twice when a database connection goes silent** right after the relay accepted it, for example in a failover. The service writes the delivery record again on another connection. When that fails too, it does not know that the clinician has the page: it also mails the next recipients, such as the fallback mailbox, and the first ones again at the next try. The log shows `delivery_record_failed` with `delivered=true`. Treat such a page like any other: one acknowledgement ends them all.

**Old crises can page again.** The first start with the consumer group `solace-group-notifications` reads every safety event that Kafka still holds (7 days by default). In an environment that was already in use, clinicians can get pages about old crises. Before that deploy:

1. Tell everyone on call and whoever watches the fallback mailbox, with the time of the deploy.
2. Compare `Detected at` in each page with the time of the deploy. An older one may already have been handled. Check the patient record, then acknowledge it. Do not ignore it: it may be a page that nobody ever got.

### When no notification container runs

Only then read the same three lists with `psql`. The audit trail cannot see this, so write into the incident record at once: your name, the time and the alert ids (or the ids of the dead letters and events) that you saw.

```bash
docker compose exec postgres psql -U postgres -d solace -c "SELECT alert_id, user_id, max_level, opened_at, last_paged_at, page_count, pages_requested, repage_count FROM crisis_alerts WHERE status = 'open' ORDER BY opened_at"
docker compose exec postgres psql -U postgres -d solace -c "SELECT id, event_type, user_id, dlq_entry_at, redrive_count, is_retriable, error_type, consumer_group FROM event_dead_letter WHERE NOT resolved AND (consumer_group = 'solace-group-notifications' OR (consumer_group LIKE 'outbox:%' AND event_type IN ('safety.crisis.detected', 'safety.escalation.triggered'))) ORDER BY dlq_entry_at"
docker compose exec postgres psql -U postgres -d solace -c "SELECT id, event_type, aggregate_id AS user_id, created_at, status, retry_count, next_retry_at, source_service FROM event_outbox AS event WHERE event_type IN ('safety.crisis.detected', 'safety.escalation.triggered') AND (status IN ('PENDING', 'PUBLISHING') OR (status = 'FAILED' AND NOT EXISTS (SELECT 1 FROM event_dead_letter AS letter WHERE letter.user_id = event.aggregate_id AND letter.event_id = event.event_id AND letter.consumer_group = 'outbox:' || event.source_service)) OR (status = 'PUBLISHED' AND published_at > now() - interval '7 days' AND NOT EXISTS (SELECT 1 FROM processed_events AS done WHERE done.event_id = event.event_id AND done.consumer_group = 'solace-group-notifications') AND NOT EXISTS (SELECT 1 FROM event_dead_letter AS letter WHERE letter.user_id = event.aggregate_id AND letter.event_id = event.event_id AND letter.consumer_group = 'solace-group-notifications'))) ORDER BY created_at"
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `NOTIFICATION_FALLBACK_ONCALL_EMAIL` | none in strict | The mailbox paged when no clinician can be reached, and at every re-page. One address, read by a person at all hours, at a different mail provider from the relay. Strict refuses to start with a blank or placeholder address. |
| `NOTIFICATION_ALERT_COALESCE_SECONDS` | 900 | How long detections about one user stay one episode, and the least time between two updates. At least 60. |
| `NOTIFICATION_REPAGE_AFTER_SECONDS` | 900 | How long an alert waits for an acknowledgement before the next re-page. At least 10. |
| `NOTIFICATION_MAX_REPAGES` | 3 | Re-pages per page, 0 to 10. 0 switches re-paging off. |
| `NOTIFICATION_ACK_BASE_URL` | `https://api.<DOMAIN>` in strict | The start of the acknowledgement link. It must reach Caddy from a clinician's phone. |
| `EMAIL_SMTP_TLS_MODE` | `starttls` in strict | `starttls` (port 587, 2587 or 25) or `tls` (port 465 or 2465). Strict refuses `none`. |
| `SMS_ENABLED` | `false` | `true` adds the SMS to CRITICAL pages. It needs a provider account under a BAA (D-12): `SMS_ACCOUNT_SID`, `SMS_AUTH_TOKEN` and `SMS_FROM_NUMBER`. Strict refuses to start when one is missing or `SMS_PROVIDER_URL` is not https. An SMS that fails fires [CrisisAlertDeliveryFailed](alerting.md#crisisalertdeliveryfailed) for the channel `sms`; the mail is not affected. |

The three numbers are clinical decisions (D-06). They are fixed in `docker-compose.yml`, not in the env file. Change them only after the clinical lead agrees, then restart notification-service.

After a change of the relay, the mailbox or the on-call list, check that a clinician, a backup and the fallback mailbox really receive mail from `EMAIL_FROM_EMAIL` and that it is not filed as spam.
