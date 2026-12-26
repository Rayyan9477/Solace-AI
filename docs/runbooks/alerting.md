# Alerting runbook

Prometheus evaluates `infrastructure/prometheus/rules/solace.yml` every 15 seconds. Alertmanager mails firing and resolved alerts to `ALERTMANAGER_EMAIL_TO`. [What alerting cannot see](#what-alerting-cannot-see) lists the gaps.

- Subject: `[Solace ALERT FIRING] <alert name> <service>`, or `[Solace ALERT RESOLVED] ...`.
- Alerts with `path="crisis"` watch the way from a detected crisis to a clinician. While they fire, the mail repeats every hour. Every other alert repeats every four hours.
- `RESOLVED` means that the condition is gone from the metrics. It does not mean that a person was helped. It comes late on purpose: 1 hour after the last failure for the alerts that count failures, 5 minutes after the backlog, lag and dead-letter alerts clear, and about 2 minutes after an acknowledgement.
- The six alerts that count failures ([CrisisAlertDeliveryFailed](#crisisalertdeliveryfailed), [CrisisEventPublishFailures](#crisiseventpublishfailures), [RateLimitBackendErrors](#ratelimitbackenderrors), [TokenRevocationCheckErrors](#tokenrevocationcheckerrors), [MonitoringAlertDeliveryFailed](#monitoringalertdeliveryfailed), [TherapyTurnsFailedAtRisk](#therapyturnsfailedatrisk)) come in two parts. **A `FIRING` mail alone does not mean that they still fail.** Read [Is it still happening](#is-it-still-happening).
- A mail holds service, consumer group, topic, channel and metric names only. Never paste user ids, addresses or message text into a reply, a ticket or a silence comment.

**A crisis alert means that a person in danger may be waiting for a clinician who does not know.** Tell the on-call clinical lead first, then look for the cause.

## Set up

Every `docker compose` command in this runbook needs the environment's settings file, which holds no secret (`/etc/solace/staging.env` on staging), and the same three compose files. Only root can read that file: open a root shell (`sudo -i`), go to the repository root (`/opt/solace` on the AWS host) and set both once in each shell (Compose 2.24 or later, as for `docker-compose.prod.yml`):

```bash
export COMPOSE_ENV_FILES=/etc/solace/production.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml
```

If `docker compose` answers `no such service: alertmanager` or that a variable must be set, these two are missing in your shell.

Start Alertmanager with the rest of the stack:

```bash
docker compose up -d
```

Without `docker-compose.observability.yml` the rules still run, but nobody is mailed.

| Variable | Meaning |
|---|---|
| `ALERTMANAGER_EMAIL_TO` | The operations mailbox. Required. A person must watch it at all hours. Write `name@host` or `Name <name@host>`, and put a comma between several, never a semicolon. Names must be plain ASCII, without accents. |
| `ALERTMANAGER_EMAIL_FROM` | The sender. Required by the container, although the env contract does not enforce it. One address, in the same form, the name in plain ASCII too. The container refuses both variables in any other form (exit 64), because Alertmanager would drop every mail, or encode the address together with a non-ASCII name so that a relay can refuse it; put double quotes around a name with special characters. |
| `ALERTMANAGER_SMTP_SMARTHOST` | The relay, as `host:port` (an IPv6 address in brackets). Required; the container refuses anything else (exit 64), but it cannot see a mistyped name. Port 587 uses STARTTLS, port 465 uses TLS from the start. The container refuses port 2465 (exit 64): Alertmanager cannot speak TLS from the start there, so use 587, 2587 or 465, also when the crisis mails use 2465. |
| `ALERTMANAGER_SMTP_USERNAME` | The relay login. Set it only together with the password file below; empty means no login. |
| `ALERTMANAGER_SMTP_REQUIRE_TLS` | `true` (default) or `false`. `false` turns TLS off and is only for a local mail sink: the container refuses it for any host that is not a plain compose service name or `localhost`, and together with a login. |

**The relay password is a file, not a line of the env file.** It is an entry of the environment's SOPS file, and the render writes it into the file `ALERTMANAGER_SMTP_PASSWORD` in `SOLACE_SECRETS_DIR`; staging and production ignore a line of that name in the env file. The file must exist, and an empty one means no login. After a change render again and run `docker compose up -d --force-recreate`: a plain `up -d` keeps the old value ([secrets runbook](secrets.md)).

**Use a different mail provider from `EMAIL_SMTP_HOST` (D-12).** If both use the same relay, an outage that stops the crisis pages also stops the mail that reports it.

The container exits with code 64 and names the variable when a setting makes mail impossible or unencrypted. It then restarts in a loop, so check it after every deploy, and send a test alert:

```bash
docker compose ps alertmanager
docker compose logs --tail 20 alertmanager
docker compose exec alertmanager amtool --alertmanager.url=http://localhost:9093 alert add AlertingTest severity=page service=test
```

`ps` must show `healthy`. The test mail arrives within a minute. If it does not, read the Alertmanager log again.

## Work on an alert

Set the two `COMPOSE_` variables from [Set up](#set-up) first. In staging and production no monitoring port is published, so run the queries inside the containers:

```bash
# firing alerts
docker compose exec alertmanager amtool --alertmanager.url=http://localhost:9093 alert query
# the value behind an alert
docker compose exec prometheus promtool query instant http://localhost:9090 'solace_service_ready'
# silence one alert during planned work; keep it short and never silence path="crisis" as a whole
docker compose exec alertmanager amtool --alertmanager.url=http://localhost:9093 silence add alertname=ServiceNotReady service=analytics-service --duration=30m --author="<your name>" --comment="planned deploy"
```

### Is it still happening

An alert that counts failures stays `FIRING` for 1 hour after the last failure, so that a mail outage cannot hide it. A second part of the same alert, labelled `failing="now"`, ends 5 minutes after the last failure:

```bash
docker compose exec prometheus promtool query instant http://localhost:9090 'ALERTS{alertname="CrisisEventPublishFailures",failing="now"}'
```

- **An answer** names the channel or the services that failed in the last 5 minutes.
- **An empty answer** means no failure for 5 minutes. It does not prove a recovery: a service that is down, or that nobody uses, counts no failures. Check `ServiceNotReady` and the cause as well.
- In a mail, `failing = now` under `Firing` means the same. Under `Resolved` it means that the failures paused.
- A new failure sends another `FIRING` mail, within about 2 minutes, only if `failing="now"` had ended and Alertmanager, which looks once a minute, had mailed that. **A failure less than 7 minutes after the last one may send no mail of its own**, and neither may a failure during a mail outage. No second mail does not mean that nothing else failed: read the counter.

To see when it failed, ask for the same expression over time: `docker compose exec prometheus promtool query range --start=<unix time> --end=<unix time> --step=1m http://localhost:9090 '<expression>'`. Each period lasts until 5 minutes after its last failure.

## What alerting cannot see

- **Alerting itself.** Nothing reports that Prometheus, Alertmanager or the mail relay is down. After every deploy and at every shift change, check that `docker compose ps alertmanager` shows `healthy` and send the test alert.
- **A mail outage of more than an hour.** Alertmanager gives up on a mail after 1 minute and tries again while the alert still fires. An alert that ends before its first mail got out is never mailed. A single failure keeps its alert firing for 1 hour, so a failure that is older than that when the relay or Alertmanager comes back leaves no mail. A restart of Prometheus also ends that hour early. After such an outage, read what fired: `docker compose exec prometheus promtool query range --start=<unix time> --end=<unix time> --step=1m http://localhost:9090 'ALERTS{alertstate="firing"}'`.
- **A gauge that no service exports.** Its rule never fires. [CrisisMetricMissing](#crisismetricmissing) watches four crisis gauges. After a deploy, run `count(solace_service_ready)` by hand: an empty answer means the rule is blind.
- **A counter that no service exports.** An empty answer for a counter (its name ends in `_total`) can be normal: most have no series before the first failure. It does not tell you whether the rule works.
- **More failures soon after the last one.** A failure less than 7 minutes after the last one may send no mail of its own until the next repeat (1 hour on the crisis path, 4 hours otherwise): 5 minutes until `failing="now"` ends, plus the time until Prometheus and Alertmanager notice. Read the counter. A later failure is mailed, as long as mail works.
- **More failures during a mail outage, also a short one.** Alertmanager compares with the last mail that went out. If the first failure was mailed, a new one during the outage may show only in the next repeat, or not at all if the alert ends first. After every mail outage, read the counters and what fired, as above.
- **Whether a failure is new, right after Prometheus itself was down.** Without 5 minutes of history every failure counter above 0 looks new, so its alert fires for 1 hour. Treat it as a real failure that happened before or during the gap.
- **A failure within seconds of a service restart.** A counter that restarts and returns to the same value between two scrapes shows no change.

## A Kafka topic is missing

Kafka never creates a topic by itself (`KAFKA_AUTO_CREATE_TOPICS_ENABLE` is `"false"` in every profile). Each service that has an event plane creates the missing topics when it starts, and does not look again while it runs. If a topic goes away later, for example because the volume of the broker was replaced, it stays away until a service restarts.

**How it looks.** Kafka is healthy. A service that sends events to the topic logs `outbox_publish_failed_will_retry` with `error_type=TimeoutError`, which does not name the cause. If the topic is `solace.safety`, services also log `event_metrics_sample_failed` with `error_type=TopicNotFound`, and crisis events do not reach notification-service. The events are kept meanwhile.

1. Which topics exist? The list must hold `solace.safety`:

   ```bash
   docker compose exec -e KAFKA_HEAP_OPTS='-Xms32m -Xmx96m' kafka kafka-topics --bootstrap-server localhost:9092 --list
   ```

2. If one is missing, restart one service that has an event plane. It creates every missing topic with its configured partitions: `docker compose restart analytics-service`. This service is not needed to answer a person in crisis. If its log still shows `kafka_topics_not_ensured`, Kafka refuses it: check the broker.
3. List the topics again, and check that the backlog goes down: `solace_outbox_oldest_pending_seconds`.

**A topic with too few partitions.** The warning `kafka_topic_has_too_few_partitions` names the topic, and in `expected_partitions` how many it needs. No service alters a topic that exists: add the partitions by hand.

```bash
docker compose exec -e KAFKA_HEAP_OPTS='-Xms32m -Xmx96m' kafka kafka-topics --bootstrap-server localhost:9092 --alter --topic <name> --partitions <n>
```

Keep the small `KAFKA_HEAP_OPTS` in both commands: without it the tool takes the heap size of the broker, and the two do not fit the memory limit of the container.

## CrisisAlertDeliveryFailed

**Meaning.** Within about the last hour, notification-service tried to page a clinician about a crisis and failed on the channel in the mail, or had no clinician to page. A person may still be waiting, also when the failures have stopped. Metric: `solace_crisis_alert_delivery_total{outcome="failed"}`.

**First checks**

1. Is the crisis covered? Compare with `solace_crisis_alert_delivery_total{outcome="delivered"}`. If nothing was delivered, tell the on-call clinical lead now. Check the fallback mailbox (`NOTIFICATION_FALLBACK_ONCALL_EMAIL`) as well.
2. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="CrisisAlertDeliveryFailed",failing="now"}`: an empty answer means no failure in the last 5 minutes.
3. `docker compose logs --since 75m notification-service`: look for relay errors (login, TLS, refused recipient).
4. Check the status page and the sending limits of the relay in `EMAIL_SMTP_HOST`.
5. Check that at least one clinician is on call.
6. **Until the `RESOLVED` mail comes, look for the next person.** Another page that fails less than 7 minutes after the last one, or during a mail outage, may send no mail. Note the value of `sum by (channel) (solace_crisis_alert_delivery_total{outcome="failed"})` and query it again every few minutes. If it goes up, another page failed: start again at step 1. After a restart of notification-service it starts again from nothing, so any value above 0 is then a new failure.

**Escalate** at once to the on-call clinical lead and the notification owner. Do not wait for the cause.

## CrisisOutboxBacklog

**Meaning.** The oldest event of the service in the mail has waited in its outbox table for more than 2 minutes, so events, crisis events among them, are not reaching Kafka. They are stored, not lost. Metric: `solace_outbox_oldest_pending_seconds`.

**First checks**

1. `docker compose ps kafka` and the Kafka log: is the broker healthy, and is its disk full?
2. The log of the service in the mail: look for publish errors.
3. Kafka is healthy, but the log shows `TimeoutError` as the publish error, or `event_metrics_sample_failed` with `error_type=TopicNotFound`? Then the topic is probably missing, and no service creates it again until one restarts: go to [A Kafka topic is missing](#a-kafka-topic-is-missing).
4. Do all services have a backlog (broker problem), or only one (that service)?

**Escalate** to the on-call clinical lead after 5 minutes if safety-service or orchestrator-service is affected. Never delete rows from `event_outbox`.

## NotificationConsumerLag

**Meaning.** Notification-service is more than 10 messages behind on a topic for 5 minutes. Pages arrive late. Metric: `solace_consumer_lag{group="solace-group-notifications"}`.

**First checks**

1. `docker compose ps notification-service`. Is `ServiceNotReady` firing for it too?
2. Its log: slow or failing handlers, and mail relay timeouts.
3. Is the lag going down? Query the metric twice, a minute apart.

**Escalate** to the on-call clinical lead if the topic is `solace.safety` or the lag still grows after 10 minutes.

## CrisisConsumerStalled

**Meaning.** For 3 minutes the notification group has not caught up on `solace.safety`, the topic that carries crisis events. One crisis turn is only a few messages, so any lag counts. The consumer may be running and still make no progress.

**First checks**

1. `docker compose logs --since 10m notification-service`: is one message retried again and again?
2. Are Kafka and Postgres healthy?
3. Restart the consumer: `docker compose restart notification-service`. Unfinished messages are delivered again.

**Escalate** to the on-call clinical lead at once if the lag remains after the restart.

## DLQUnresolved

**Meaning.** The consumer group in the mail gave up on at least one message and stored it in `event_dead_letter`. For `solace-group-notifications` it can be a crisis page that nobody received. Metric: `solace_dlq_unresolved`.

**First checks**

1. Which group is it? For `solace-group-notifications`, assume an undelivered crisis page until you know better.
2. The log of the consuming service around the time of the mail shows the event type and the error.
3. Fix the cause, then have the message replayed or its work done by hand.

A group `outbox:<service>` is not a consumer: that service could not send the event, so it never reached Kafka and nobody received it. For `outbox:safety-service` and `outbox:orchestrator-service`, assume an undelivered crisis page too. If Kafka is healthy, look first for the cause in [A Kafka topic is missing](#a-kafka-topic-is-missing).

**Escalate** to the on-call clinical lead at once for `solace-group-notifications` and those two, otherwise to the owner of the service. Never delete the row: it is the only copy of what was missed.

## CrisisAlertsUnacknowledged

**Meaning.** For 20 minutes at least one crisis alert has had no clinician acknowledgement. The page may have been delivered and not read. Metric: `solace_crisis_alerts_unacknowledged`.

**A `RESOLVED` mail is not proof of an acknowledgement.** The alert survives restarts of notification-service, and an outage of up to 6 hours. After a longer outage it resolves although the person may still wait. If `ServiceNotReady notification-service` fired in the meantime, check that a clinician acknowledged the case. The count covers all open cases, so an alert that keeps firing may be about a newer one. An acknowledgement in the last 2 minutes before the alert can still raise it.

**First checks**

1. Phone the on-call clinician, then the clinical lead. Do this first.
2. Is `CrisisAlertDeliveryFailed` firing too? Then the page was not delivered.
3. Can the clinician open the acknowledgement link? Check that user-service, notification-service and Caddy are up.

How a case is paged, paged again and acknowledged: [crisis-escalation.md](crisis-escalation.md).

**Escalate** to the clinical lead at once. Close the case only when a clinician has acknowledged it.

## CrisisEventPublishFailures

**Meaning.** The service in the mail could not hand an event to Kafka at least once within about the last hour. The event may be a crisis event. Metric: `solace_event_publish_failures_total`.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="CrisisEventPublishFailures",failing="now"}`: an empty answer means no failure in the last 5 minutes. Do step 3 in both cases.
2. Kafka: `docker compose ps kafka` and its log. If it is healthy, check the topics too: [A Kafka topic is missing](#a-kafka-topic-is-missing).
3. The log of the service since the first failure: is the event still in the outbox, waiting for the next attempt, or was it dropped?
4. Watch `CrisisOutboxBacklog`: a lasting broker outage raises that alert next.

**Escalate** to the on-call clinical lead if the service is safety-service or orchestrator-service, and step 1 still names it 10 minutes after the first mail or step 3 shows a dropped event. Tell the owner of the service otherwise.

## TherapyTurnsFailedAtRisk

**Meaning.** Within about the last hour, therapy-service failed at least one turn of a person at risk (the message was at ELEVATED or above, or the conversation was in a crisis watch) with an unexpected error. These people got the safe fallback reply with the crisis resources, not a therapy answer. The request answered HTTP 200, so no other alert sees it. For a message at HIGH or CRITICAL the service still sends the page. Metric: `solace_therapy_failed_turns_total{level}`.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="TherapyTurnsFailedAtRisk",failing="now"}`: an empty answer means no failure in the last 5 minutes. Do step 2 in both cases.
2. `docker compose logs --since 75m therapy-service`: `therapy_turn_failed` names the `error_type` and the session. Look also for `therapy_crisis_event_publish_failed`, `therapy_crisis_event_unpublished` and `therapy_crisis_not_kept`: then a page or the record of a crisis may be missing.
3. How many, and at which levels: `sum by (level) (solace_therapy_failed_turns_total)`. It starts again from 0 when therapy-service restarts. A `CRITICAL` or `HIGH` count means that people in crisis got the fallback: check that their pages arrived and were acknowledged.
4. Is it every turn or a few? Check `ServiceNotReady`, Redis, Postgres and the last deploy of therapy-service. If it began with a deploy, roll it back.

**It is over** when step 1 is empty and therapy turns are answered again: an empty answer alone can also mean that nobody at risk wrote.

**Escalate** to the on-call clinical lead at once if step 3 shows `HIGH` or `CRITICAL`, and to the therapy service owner in every case. If step 1 still names the service 10 minutes after the first mail, the service answers people at risk with the fallback: tell the clinical lead.

## CrisisMetricMissing

**Meaning.** For 10 minutes no service has exported the metric named in the `metric` label of the mail, so the rule that needs it is blind. No other alert reports the problem that rule watches.

| `metric` | Blind alert | Exported by |
|---|---|---|
| `solace_crisis_alerts_unacknowledged` | `CrisisAlertsUnacknowledged` | notification-service |
| `solace_consumer_lag` | `CrisisConsumerStalled`, `NotificationConsumerLag` | every service with an event plane |
| `solace_outbox_oldest_pending_seconds` | `CrisisOutboxBacklog` | safety-service, for its own outbox |
| `solace_dlq_unresolved` | `DLQUnresolved` | notification-service for `solace-group-notifications`, safety-service for `outbox:safety-service` (see the `group` label) |

**First checks**

1. Is the exporting service up? If `ServiceNotReady` fires for it, work on that first.
2. If it is up, look for the metric in its `/metrics` answer. If it is absent, the last deploy renamed or dropped it: roll back, or fix the rule and the service together. For `solace_consumer_lag`, first search the service logs for `event_metrics_sample_failed` with `error_type=TopicNotFound`: Kafka has no topic `solace.safety`, so crisis events do not reach notification-service. Go to [A Kafka topic is missing](#a-kafka-topic-is-missing).
3. Until the metric is back, check by hand what the blind alert watches: open crisis cases, or the notification and safety logs.

**Escalate** to the on-call clinical lead if crisis cases cannot be watched by hand, and to the owner of the exporting service.

## ServiceNotReady

**Meaning.** For 2 minutes Prometheus could not scrape the service, or a critical readiness check failed. Metrics: `up{job="solace-services"}` and `solace_service_ready`.

**First checks**

1. `docker compose ps <service>` and its log.
2. If it is up, query `solace_readiness_check_ok{service="<service>"} == 0`. It names the failing check, for example Postgres, Redis or Kafka.
3. Do several services fail together? Then look at the shared dependency.

**Escalate** to the on-call clinical lead at once if safety-service, orchestrator-service or notification-service is down: people in crisis may get no answer, or no clinician is told. Otherwise tell the owner of the service.

## RateLimitBackendErrors

**Meaning.** Within about the last hour, the service in the mail could not reach Redis to count requests. It may work again by now. While Redis is away, login and the other auth routes answer 503, and all other routes, chat included, run without a limit (D-26). Metric: `solace_rate_limit_backend_errors_total`.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="RateLimitBackendErrors",failing="now"}`: an empty answer means no failure in the last 5 minutes.
2. `docker compose ps redis` and its log: memory, disk, a refused password.
3. If only one service is affected, check its `REDIS_URL` (by name; never print the value).
4. Watch the request rate for abuse: `sum by (service) (rate(solace_http_requests_total[5m]))`.

**Escalate** to the platform owner if step 1 still names a service 10 minutes after the first mail: users cannot sign in until Redis is back. If step 1 is empty and Redis is healthy, the outage is over. Find its cause in working hours.

## TokenRevocationCheckErrors

**Meaning.** The service in the mail could not ask Redis whether a token or a session is revoked, and accepted the access or service token (refresh tokens and API keys are refused). This happened within about the last hour and may be over. While Redis is away, a logged-out or stolen token works until it expires. Metric: `solace_token_revocation_check_errors_total`.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="TokenRevocationCheckErrors",failing="now"}`: an empty answer means no failure in the last 5 minutes. Do step 3 in both cases.
2. Redis, as for [RateLimitBackendErrors](#ratelimitbackenderrors). The two alerts usually fire together.
3. Was a session revoked for a security reason (stolen device, password reset) before or during the failures? [Is it still happening](#is-it-still-happening) shows how to find when they were. List those accounts for the security owner.

**Escalate** to the security owner at once if step 3 finds a session, also when the failures have stopped. Otherwise tell the platform owner if step 1 still names a service 10 minutes after the first mail.

## MonitoringAlertDeliveryFailed

**Meaning.** Within about the last hour, notification-service had a risk monitoring summary to send and no clinician and no fallback mailbox accepted it. A summary is about a patient whose risk was assessed as elevated but not as a crisis. Nobody is paged for that, so this mail is the only notice a clinician gets. **Nothing is lost:** the service keeps the summary, adds new assessments to it and tries it again, first after a minute and then with growing pauses of up to an hour, until somebody has it. Metric: `solace_monitoring_alert_delivery_total{outcome="failed"}`.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="MonitoringAlertDeliveryFailed",failing="now"}`: an empty answer means no failure in the last 5 minutes. A summary can still be owed then, because the pauses are longer than that. Step 4 shows it.
2. Does [CrisisAlertDeliveryFailed](#crisisalertdeliveryfailed) fire too? Then crisis pages fail as well: work on that alert first. The cause is usually the same.
3. `docker compose logs --since 75m notification-service`: `risk_alert_delivery_failed` names the error types. `NoRecipient` means that no clinician is on call and no fallback mailbox is set. For the others check the relay as for [CrisisAlertDeliveryFailed](#crisisalertdeliveryfailed).
4. How many summaries are owed, and since when? The query names no patient. The number falls to 0 within about an hour after the cause is gone, and at once after a restart of notification-service.

   ```bash
   docker compose exec postgres psql -U postgres -d solace -c "SELECT count(*), min(window_started_at) FROM risk_alert_windows WHERE status <> 'sent' AND window_started_at < now() - interval '20 minutes'"
   ```

**Escalate** to the on-call clinical lead if step 4 still shows a summary that is more than 2 hours old: they decide who looks after these patients until the mail works. Otherwise tell the notification owner.
