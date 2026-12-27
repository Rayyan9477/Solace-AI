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
| `acknowledged` | Somebody took it over. | Same or lower level: one update per window, to who acknowledged it, or to the clinicians of the first page if that is unknown (after a link or an admin's acknowledgement, until a clinician acknowledges by id). Higher level: the episode is `open` again, with a new page and new re-pages. |
| `resolved` | Finished. | A new episode with its own page. The same event again sends nothing. |

After the window, a new detection starts a new episode, also when the old one is still open.

Who gets a page:

1. The clinicians assigned to the patient (the care team). A patient without any: the primary clinicians on call.
2. When none of those mails is accepted: the primary clinicians on call who were not tried yet, and the fallback mailbox.
3. The backups at once, together with the fallback mailbox, when there is no primary clinician left to try. When the care team and the primaries on call were tried and all failed, the backups are added about 15 seconds later.

A page for a rise after an acknowledgement also goes to who acknowledged (if known) and, for CRITICAL, to the primaries on call.

**The primary on call is not paged when a care-team mailbox accepted the first page.** If that clinician is off duty, the person on call does not know. Re-pages go to the backups and the fallback mailbox, not to the primary. This is an open point of decision D-06. Until it is decided, whoever watches the fallback mailbox phones the primary on call at the first re-page.

## Acknowledging a crisis alert

1. Open the link in the newest page and check the level.
2. Press **Acknowledge the alert**. Opening the link alone acknowledges nothing.
3. Sign in and acknowledge the same alert by its id: `POST /api/v1/notifications/crisis-alerts/{alert_id}/acknowledge`, see the table below. The alert id is in the page. **The link alone does not open the patient record**, because it does not say who used it, unless the patient is assigned to you.
4. Open the patient record and act.

- With a login at hand, leave out the link and start with step 3. It acknowledges the alert too.
- Step 3 records your name on the alert: the first clinician who does it gets the access, for 72 hours from the first acknowledgement (by link, by an admin or by id). It sends no page and changes nothing else. Do it before anybody resolves the alert.
- **After a rise, do step 3 again, with the new level, also when you did it before.** The alert is open again and needs a new acknowledgement. When that comes by link or by an admin, the alert names nobody any more: your access to the record ends, and the updates no longer go to you, until you do step 3 again. When another clinician does step 3 before you, the access is theirs.
- If the record is closed to you, first do step 3 again. If that is accepted and the record stays closed, another clinician was first: ask them, or have the patient assigned to you.
- An admin's acknowledgement ends the re-pages and is in the audit trail with the admin's id, but it opens no record and puts no name on the alert: a clinician still has to do step 3. An admin acknowledges only when a clinician has confirmed that they take over. After a link it changes nothing. After a rise it takes off the name of the clinician who had the alert before: tell that clinician to do step 3 again.
- A link works for **24 hours** and can acknowledge once. Every recipient has their own link, but the alert does not show who used it. Do not forward it.
- **A confirmation can be refused** (HTTP 409): the level rose after the form was opened. The alert is still open. Check the level on the page and confirm again.
- "Link not valid" means that nothing was acknowledged. Use the link in the newest page.
- "Try again" means that the service did not answer. Treat the alert as not acknowledged.
- The mails to the fallback mailbox have a link too. Use it only when a clinician has confirmed that they take over: it ends the re-pages.

With a clinician or admin login (`Authorization: Bearer <token>`):

| Task | Request | Through Caddy |
|---|---|---|
| Acknowledge | `POST /api/v1/notifications/crisis-alerts/{alert_id}/acknowledge` | yes |
| Resolve | `POST /api/v1/notifications/crisis-alerts/{alert_id}/resolve` | yes |
| List | `GET /api/v1/notifications/crisis-alerts?status=open` | **no**, only inside the Docker network |

Send the level that you saw with the acknowledgement, as `{"level": "HIGH"}` or `{"level": "CRITICAL"}`. If the alert is at another level, open or acknowledged by link only, nothing is acknowledged: the answer is HTTP 409 `ALERT_LEVEL_CHANGED` with the current level. Check the patient again, then send that level. A request without `level` still acknowledges, whatever the level is by then. A level that cannot be read is refused with HTTP 422.

Without the list, an operator finds the open alerts, oldest first, as below. For every `docker compose` command, first do [Set up](alerting.md#set-up) in alerting.md.

```bash
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup open-alerts --operator "<your login>"
```

The command writes one row into the audit trail for each patient it shows, with your login, before it prints. Give your own work login, such as `j.doe`: no full name and no address. When the trail cannot be written it prints nothing and says why. Try again; if a person may be in danger, add `--emergency`: it then prints all the same. If its last line says that rows are missing, write your name, the time and the alert ids into the incident record.

The reference in a page is the first 8 characters of `alert_id`. A page about a patient without crisis-contact consent names nobody, so the clinician may need the `user_id` from here to find the record: give it by phone. `page_count` 0 means that no clinician has had any page yet.

## Re-paging and the fallback mailbox

- An alert that is still open `NOTIFICATION_REPAGE_AFTER_SECONDS` (15 minutes) after its last page is sent again, at most `NOTIFICATION_MAX_REPAGES` (3) times. The service looks every 30 seconds.
- A re-page goes to **every backup on call and the fallback mailbox**. The subject ends with `(re-page 1)`, `(re-page 2)` and so on.
- If no backup is on call, or the on-call list cannot be read, only the fallback mailbox gets it, and [CrisisAlertDeliveryFailed](alerting.md#crisisalertdeliveryfailed) fires. Keep one backup on call at all times.
- A re-page that only the fallback mailbox accepted counts as sent if a clinician had the page before it. If not, the service keeps trying the clinicians as well.
- **A re-page that reached nobody is not lost.** The service tries it again until a backup or the fallback mailbox accepts it. These tries go to every backup on call, the fallback mailbox and also the clinicians under [Episode lifecycle](#episode-lifecycle). Those clinicians get an ordinary page, without `(re-page N)`, also when they already had one. A try uses up no further re-page.
- A mail outage does use up re-pages: each one counts when it is due, whether or not it arrives. After an outage of 45 minutes or more, everybody gets one last mail when mail works again, and then the service is silent. So `(re-page 3)` can be the first mail about an alert.
- Once a clinician who had the page acknowledges, a waiting re-page is not sent any more.
- **After the last re-page the service is silent** until a new detection comes. The alert stays open, and [CrisisAlertsUnacknowledged](alerting.md#crisisalertsunacknowledged) keeps firing.

**A person must read the fallback mailbox at all hours.** For every mail in it:

1. Phone the primary on call, then the backup, then the clinical lead, until one of them takes the alert over.
2. Ask them to acknowledge it with their own link, or use the link in the mailbox for them.
3. `(re-page 3)` is the last mail about this alert. Do not leave it before a clinician has confirmed.

An accepted mail is not a read mail: a mailbox can bounce it later. Only an acknowledgement ends the re-pages.

## When delivery fails (DLQ and re-drive)

**The mail fails.** The page stays pending. The service tries again every 15 seconds for the first 5 minutes and then about every 3 minutes, without an end, until a clinician has it or the alert is resolved. A re-page waits for a backup or the fallback mailbox instead, and stops at the acknowledgement (see [Re-paging](#re-paging-and-the-fallback-mailbox)). Nothing has to be sent by hand. Check the relay as described under [CrisisAlertDeliveryFailed](alerting.md#crisisalertdeliveryfailed), and phone a clinician meanwhile.

**The event cannot be handled**, for example because of a database error. The consumer tries it 5 times and then stores it in `event_dead_letter`. notification-service handles it again by itself (the re-drive), first within about a minute and then with growing pauses of up to an hour. The page goes out as soon as it works. After 10 failed re-drives, or at once for an event that it cannot read, the row is parked: it is not tried again. [DLQUnresolved](alerting.md#dlqunresolved) fires while a row is unresolved, parked or not.

```bash
docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup dead-letters --operator "<your login>"
```

It leaves the same rows in the audit trail as the list of the open alerts, and takes `--emergency` too. `consumer_group` says who gave up: `solace-group-notifications` is notification-service itself, and `outbox:<service>` a service that could not send the event ([The event was never sent](#the-event-was-never-sent)). For a row of `solace-group-notifications`:

- `is_retriable` is `t`: fix the cause; the row is handled at its next turn.
- `is_retriable` is `f` (parked): assume a crisis that nobody was told about. Give the user id to the on-call clinician by phone, then give the row to the engineering team. No command re-drives a parked row yet. Never delete it.
- Do not print `original_event` or `raw_payload`: they can hold what the patient wrote.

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
