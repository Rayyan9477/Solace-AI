# Alerting runbook

Prometheus evaluates `infrastructure/prometheus/rules/solace.yml` every 15 seconds. Alertmanager mails firing and resolved alerts to `ALERTMANAGER_EMAIL_TO`. [What alerting cannot see](#what-alerting-cannot-see) lists the gaps.

- Subject: `[Solace ALERT FIRING] <alert name> <service>`, or `[Solace ALERT RESOLVED] ...`.
- Alerts with `path="crisis"` watch the way from a detected crisis to a clinician. While they fire, the mail repeats every hour. Every other alert repeats every four hours.
- `RESOLVED` means that the condition is gone from the metrics. It does not mean that a person was helped. It comes late on purpose: 1 hour after the last failure for the alerts that count failures, 5 minutes after the backlog, lag and dead-letter alerts clear, and about 2 minutes after an acknowledgement.
- The eight alerts that count failures ([CrisisAlertDeliveryFailed](#crisisalertdeliveryfailed), [CrisisEventPublishFailures](#crisiseventpublishfailures), [RateLimitBackendErrors](#ratelimitbackenderrors), [TokenRevocationCheckErrors](#tokenrevocationcheckerrors), [AuditWriteFailures](#auditwritefailures), [CrisisResourcesLocaleFallback](#crisisresourceslocalefallback), [MonitoringAlertDeliveryFailed](#monitoringalertdeliveryfailed), [TherapyTurnsFailedAtRisk](#therapyturnsfailedatrisk)) come in two parts. **A `FIRING` mail alone does not mean that they still fail.** Read [Is it still happening](#is-it-still-happening).
- Some alerts come from a line in a log, not from a metric ([Finding logs](#finding-logs)). They come in the same two parts as the alerts that count failures.
- A mail holds service, consumer group, topic, channel, mount point and metric names, and fixed reason codes, only. Never paste user ids, addresses or message text into a reply, a ticket or a silence comment.

**A crisis alert means that a person in danger may be waiting for a clinician who does not know.** Tell the on-call clinical lead first, then look for the cause.

## Set up

Every `docker compose` command in this runbook needs the environment's settings file, which holds no secret (`/etc/solace/staging.env` on staging), and the same four compose files. Only root can read that file: open a root shell (`sudo -i`), go to the repository root (`/opt/solace` on the AWS host) and set both once in each shell (Compose 2.24 or later, as for `docker-compose.prod.yml`):

```bash
export COMPOSE_ENV_FILES=/etc/solace/production.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
```

If `docker compose` answers `no such service: alertmanager` or that a variable must be set, these two are missing in your shell.

Start Alertmanager with the rest of the stack:

```bash
docker compose up -d
```

Without `docker-compose.observability.yml` the rules still run, but nobody is mailed, nothing measures the disks, nothing restarts a service that hangs, the logs of a replaced container are gone and the [alerts on log lines](#finding-logs) do not exist. Without `docker-compose.backup.yml` nothing is backed up ([backup runbook](backup-restore.md)), and [BackupStale](#backupstale) and [WalArchiveStale](#walarchivestale) fire.

| Variable | Meaning |
|---|---|
| `ALERTMANAGER_EMAIL_TO` | The operations mailbox. Required. A person must watch it at all hours. Write `name@host` or `Name <name@host>`, and put a comma between several, never a semicolon. Names must be plain ASCII, without accents. |
| `ALERTMANAGER_EMAIL_FROM` | The sender. Required by the container, although the env contract does not enforce it. One address, in the same form, the name in plain ASCII too. The container refuses both variables in any other form (exit 64), because Alertmanager would drop every mail, or encode the address together with a non-ASCII name so that a relay can refuse it; put double quotes around a name with special characters. |
| `ALERTMANAGER_SMTP_SMARTHOST` | The relay, as `host:port` (an IPv6 address in brackets). Required; the container refuses anything else (exit 64), but it cannot see a mistyped name. Port 587 uses STARTTLS, port 465 uses TLS from the start. The container refuses port 2465 (exit 64): Alertmanager cannot speak TLS from the start there, so use 587, 2587 or 465, also when the crisis mails use 2465. |
| `ALERTMANAGER_SMTP_USERNAME` | The relay login. Set it only together with the password file below; empty means no login. |
| `ALERTMANAGER_SMTP_REQUIRE_TLS` | `true` (default) or `false`. `false` turns TLS off and is only for a local mail sink: the container refuses it for any host that is not a plain compose service name or `localhost`, and together with a login. |

**The relay password is a file, not a line of the env file.** It is an entry of the environment's SOPS file, and the render writes it into the file `ALERTMANAGER_SMTP_PASSWORD` in `SOLACE_SECRETS_DIR`; staging and production ignore a line of that name in the env file. The file must exist, and an empty one means no login. After a change render again, [stop the services in order](deploy.md#stop-the-services-in-order) and run `docker compose up -d --force-recreate --no-build` with the `SOLACE_IMAGE_TAG` of the release that ran: a plain `up -d` keeps the old value ([secrets runbook](secrets.md#change-a-secret-on-a-running-stack)).

**Use a different mail provider from `EMAIL_SMTP_HOST` (D-12).** If both use the same relay, an outage that stops the crisis pages also stops the mail that reports it.

The container exits with code 64 and names the variable when a setting makes mail impossible or unencrypted. It then restarts in a loop, so check it after every deploy, and send a test alert:

```bash
docker compose ps alertmanager
docker compose logs --tail 20 alertmanager
docker compose exec alertmanager amtool --alertmanager.url=http://localhost:9093 alert add AlertingTest severity=page service=test
```

`ps` must show `healthy` (after a full disk ask whether it [really runs](#does-it-really-run)). The test mail arrives within a minute. If it does not, read the Alertmanager log again.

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

### Does it really run

`docker compose ps` shows what Docker wrote down last. After a full disk that can be wrong for good: it says `Up (healthy)` for a database or a broker that has ended, and `docker compose up -d` then says `Running` and starts nothing. So ask for the state itself, before you trust the list, and before you stop a service that may hold a crisis in memory:

```bash
for S in postgres redis zookeeper kafka loki; do ID=$(docker compose ps -a -q "$S") && [ -z "$ID" ] && echo "$S no container" || echo "$S $(docker inspect --format '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}' $ID)"; done
```

Ask for any other service in the same way: put its name into the list. Each line must say `running`, and `healthy` if it has a health check. `exited healthy` means that it is dead: the second word is old. Was the disk full? Then go on with [After a full disk](#after-a-full-disk). Otherwise read its log, and start one that says `exited` with `docker compose restart <service>`, never with `up -d`. A line with no state means that Docker did not answer, not that the service is dead: ask again, and restart nothing before you know. `no container` means that Docker did answer: nobody has created that one, so it holds nothing. Step 2 of [After a full disk](#after-a-full-disk) creates it.

### Is it still happening

An alert that counts failures stays `FIRING` for 1 hour after the last failure, so that a mail outage cannot hide it. A second part of the same alert, labelled `failing="now"`, ends 5 minutes after the last failure:

```bash
docker compose exec prometheus promtool query instant http://localhost:9090 'ALERTS{alertname="CrisisEventPublishFailures",failing="now"}'
```

- **An answer** names the channel or the services that failed in the last 5 minutes.
- **An empty answer** means no failure for 5 minutes. It does not prove a recovery: a service that is down, or that nobody uses, counts no failures. Check `ServiceNotReady` and the cause as well. **On a full disk it means nothing:** Prometheus then stores no new value ([HostDiskUsage](#hostdiskusage)).
- In a mail, `failing = now` under `Firing` means the same. Under `Resolved` it means that the failures paused.
- A new failure sends another `FIRING` mail, within about 2 minutes, only if `failing="now"` had ended and Alertmanager, which looks once a minute, had mailed that. **A failure less than 7 minutes after the last one may send no mail of its own**, and neither may a failure during a mail outage. No second mail does not mean that nothing else failed: read the counter.

To see when it failed, ask for the same expression over time: `docker compose exec prometheus promtool query range --start=<unix time> --end=<unix time> --step=1m http://localhost:9090 '<expression>'`. Each period lasts until 5 minutes after its last failure.

## What alerting cannot see

- **Alerting itself.** Nothing on this host reports that Prometheus, Alertmanager or a mail relay is down. The stack `solace-staging-watch` does it from outside, through SNS and not through the relays: the host sends a heartbeat every 5 minutes, and three alarms read it ([alert path](#solace-staging-watch-alert-path), [mail relay](#solace-staging-watch-mail-relay), [edge](#solace-staging-watch-edge)). Until that stack is deployed, its mail is confirmed and its three alarms say `OK`, nobody is told. The heartbeat logs in to the relays and sends no mail, so it does not see a relay that takes the login and then drops the mail: after every deploy and at every shift change, send the test alert.
- **Anything that begins on a full disk.** Prometheus is on the same disk as the database. When that is full it stores no value any more, but goes on running and answers `/-/healthy` and `/-/ready` with yes. A failure that begins then raises no alert, and one from before ends a few minutes later with a `RESOLVED` that is not true. So an empty answer and a `RESOLVED` are worth nothing until there is space again: work with [HostDiskUsage](#hostdiskusage).
- **Whether autoheal works.** Nothing reports that `autoheal` or `docker-socket-proxy` is down; then a service that hangs stays hung, and [ServiceNotReady](#servicenotready) is the only mail. `docker compose ps autoheal docker-socket-proxy` must show both `healthy`. That list can be wrong: [does it really run](#does-it-really-run)?
- **What no rule watches in the logs.** Only the events of the [alerts on log lines](#finding-logs) are watched, and only while the pipeline works ([LogPipelineDown](#logpipelinedown)).
- **A mail outage of more than an hour.** Alertmanager gives up on a mail after 1 minute and tries again while the alert still fires. An alert that ends before its first mail got out is never mailed. A single failure keeps its alert firing for 1 hour, so a failure that is older than that when the relay or Alertmanager comes back leaves no mail. A restart of Prometheus also ends that hour early. After such an outage, read what fired: `docker compose exec prometheus promtool query range --start=<unix time> --end=<unix time> --step=1m http://localhost:9090 'ALERTS{alertstate="firing"}'`.
- **A gauge that no service exports.** Its rule never fires. [CrisisMetricMissing](#crisismetricmissing) watches five crisis gauges. After a deploy, run `count(solace_service_ready)` by hand: an empty answer means the rule is blind.
- **A disk that node-exporter may not look at.** [HostDiskUsage](#hostdiskusage) watches only the file systems that it can measure. After a deploy, run `node_filesystem_device_error == 1`: each answer is a mount point that nobody watches. `node_filesystem_size_bytes` must list the root file system and the volume of `BACKUP_TARGET_DIR`.
- **Whether a backup can be restored.** The backup alerts know its age only. The restore drill is in the [backup runbook](backup-restore.md).
- **A counter that no service exports.** An empty answer for a counter (its name ends in `_total`) can be normal: most have no series before the first failure. It does not tell you whether the rule works.
- **More failures soon after the last one.** A failure less than 7 minutes after the last one may send no mail of its own until the next repeat (1 hour on the crisis path, 4 hours otherwise): 5 minutes until `failing="now"` ends, plus the time until Prometheus and Alertmanager notice. Read the counter. A later failure is mailed, as long as mail works.
- **More failures during a mail outage, also a short one.** Alertmanager compares with the last mail that went out. If the first failure was mailed, a new one during the outage may show only in the next repeat, or not at all if the alert ends first. After every mail outage, read the counters and what fired, as above.
- **Whether a failure is new, right after Prometheus itself was down.** Without 5 minutes of history every failure counter above 0 looks new, so its alert fires for 1 hour. Treat it as a real failure that happened before or during the gap.
- **A failure within seconds of a service restart.** A counter that restarts and returns to the same value between two scrapes shows no change.

## solace-staging-watch-alert-path

A mail of AWS, not of Alertmanager. For about 15 minutes the heartbeat of the host said that Prometheus did not evaluate its rules or did not reach Alertmanager, or the host sent nothing at all. **Until it is repaired, no alert about the services reaches anybody.** An alarm mails only when it changes its state, so no second mail comes.

1. Tell the on-call clinical lead that failures of the crisis path are not reported now. The crisis pages themselves go another way, and may still work.
2. Do all three alarms say `ALARM`? Then the host was rebooted and waits for its secrets (DEPLOY.md 6.5), or it sends nothing: it is stopped, or its heartbeat does not run. Open a session (DEPLOY.md section 4).
3. On the host, as root:

   ```bash
   bash /opt/solace/deploy/host/solace-host.sh check
   journalctl -u solace-heartbeat -n 20 --no-pager
   systemctl list-timers solace-heartbeat.timer
   ```

   Each heartbeat has a line for each of its three values: `1`, or `0` with the reason. `CloudWatch did not take the heartbeat` means that the stack may be fine: look at the instance role and the way out of the host. A heartbeat that is not listed at all was never installed: `solace-host.sh first-start` does it. When the stack runs, it installs only the heartbeat and refuses the rest, which is right.

   The line `AlertPathOk=0` has one of these reasons:
   - `docker compose exec failed`: Prometheus does not run, or Alertmanager does not answer it. After a reboot this is normal: run `solace-host.sh unlock`, then `first-start` (DEPLOY.md 6.5).
   - `Prometheus did not evaluate its rules in the last 2 minutes`: it has just started, or it is overloaded. Look once more after five minutes, then read its log.
   - `Prometheus has no rules` or `Prometheus cannot evaluate a rule`: a rule file is missing, or does not fit the running version.
   - `TooLate`: docker or the check did not answer within a minute. The host is overloaded, or its disk is full: `uptime`, `df -h`.
   - `the settings of the stack`, in all three lines: nothing could be asked, so all three values are `0`, and the services may be fine. `docker compose config failed`: docker does not work, or the settings file is wrong. `there is not exactly one settings file in /etc/solace`: DEPLOY.md 6.1.
   - Another word is the name of an error that nobody expected. Give the line to an engineer.
4. Repair Prometheus or Alertmanager: `docker compose ps prometheus alertmanager` (after a full disk the list can be wrong: [does it really run](#does-it-really-run)?), then `docker compose logs --tail 50` of the one that does not run ([Set up](#set-up)).
5. Send the test alert ([Set up](#set-up)), and read what fired in the meantime ([What alerting cannot see](#what-alerting-cannot-see), "A mail outage of more than an hour").
6. Look until the alarm says `OK` (DEPLOY.md 3.1). It then sends no mail.

## solace-staging-watch-mail-relay

A mail relay did not take the login of the host for about 15 minutes, Alertmanager failed to send its mails, or the host sent nothing at all. **Crisis pages or alerts may not arrive.**

1. Tell the on-call clinical lead and the clinicians on call by phone that pages may not come, before you look for the cause. Until it is repaired, look every few minutes who waits, and phone the clinician on call for each one ([crisis escalation](crisis-escalation.md)).
2. On the host, as root:

   ```bash
   bash /opt/solace/deploy/host/solace-host.sh check
   journalctl -u solace-heartbeat -n 20 --no-pager
   ```

   The line `MailRelayOk=0` names what is broken, and the reason:
   - `FileNotFoundError`: the rendered logins are not on the host. After a reboot this is normal: run `solace-host.sh unlock`, then `first-start` (DEPLOY.md 6.5).
   - `the relay of the crisis mails`: `EMAIL_SMTP_HOST`, Amazon SES. The pages do not go out. Go on with [CrisisAlertDeliveryFailed](#crisisalertdeliveryfailed).
   - `the relay of the alert mails`: `ALERTMANAGER_SMTP_SMARTHOST`, the second provider. Pages work, and no alert arrives.
   - `the alert mails`: `Alertmanager failed to send a mail`: the login works, and the mails are refused all the same. `docker compose logs --tail 50 alertmanager` has the answer of the relay.
   - `SMTPAuthenticationError`: the relay refuses the login. The login was revoked, or the rendered file is an old one ([secrets runbook](secrets.md)).
   - `gaierror: the name was not found (DNS)`: the host cannot look up the name of the relay. When both relays say it, the DNS of the host is broken. When one says it, its name in the settings is wrong.
   - `timeout`, `TooLate`, `ConnectionRefusedError` or `OSError`: the relay is down, or the way out of the host is.
   - `no TLS or no login is set` or `no TLS is set`: the settings file, or an empty value in the encrypted file ([secrets runbook](secrets.md)). Nothing was sent to the relay.
   - `SSLCertVerificationError`: the certificate of the relay does not fit its name. `SSLError`: the port and the kind of TLS in the settings do not fit together (`tls` is for 465, `starttls` for 587). `SMTPNotSupportedError`: the relay offers no TLS or no login on this port, so the port in the settings is wrong. `SMTPServerDisconnected`: the relay hung up; look at its status page.
   - `the count of the failed mails was not kept` is a line of its own, and no mail failed because of it. The disk of the host is full or read-only: `df -h /`.
   - `docker compose exec failed` or `Alertmanager does not say how many mails failed`: Alertmanager or Prometheus does not answer. Repair [the alert path](#solace-staging-watch-alert-path) first.
   - `the settings of the stack`, or a word that is not in this list: step 3 of [the alert path](#solace-staging-watch-alert-path).
3. When it works again, send the test alert ([Set up](#set-up)) and a test page (point 9 of the [backup runbook](backup-restore.md#before-the-services-start-again)), and tell the clinicians. Then look for crisis alerts that nobody acknowledged in the meantime ([CrisisAlertsUnacknowledged](#crisisalertsunacknowledged)).

## solace-staging-watch-edge

`https://api.<DOMAIN>/live` or `https://auth.<DOMAIN>/live` did not answer for about 15 minutes, or the host sent nothing at all. **Users cannot reach the service, and a clinician cannot open the link in a page.**

1. Tell the clinicians on call by phone: they cannot acknowledge an alert until this is repaired.
2. On the host, as root:

   ```bash
   bash /opt/solace/deploy/host/solace-host.sh check
   journalctl -u solace-heartbeat -n 20 --no-pager
   docker compose logs --tail 50 caddy
   ```

   - `HTTPError` or `a site does not answer with 200`: Caddy answers and the service behind it does not. See [ServiceNotReady](#servicenotready) for `orchestrator-service` and `user-service`.
   - `gaierror: the name was not found (DNS)`: the A records are missing or wrong (DEPLOY.md section 2), or the DNS of the host is broken; then the relays say the same.
   - `ConnectionRefusedError`, `timeout` or `TooLate`: Caddy does not run, or the A records do not point to the address of the host. After a reboot this is normal: run `solace-host.sh unlock`, then `first-start` (DEPLOY.md 6.5).
   - `SSLCertVerificationError` or `SSLError`: Caddy has no good certificate. Its log names one that it could not get.
   - `the settings of the stack`, or a word that is not in this list: step 3 of [the alert path](#solace-staging-watch-alert-path).
3. The heartbeat asks from the host itself. When it says `EdgeOk=1` and users still cannot reach the service, look at the security group and at the DNS from another network.

## A Kafka topic is missing

Kafka never creates a topic by itself (`KAFKA_AUTO_CREATE_TOPICS_ENABLE` is `"false"` in every profile). Each service that has an event plane creates the missing topics when it starts, and does not look again while it runs. If a topic goes away later, for example because the volume of the broker was replaced, it stays away until a service restarts.

**How it looks.** Kafka is healthy. A service that sends events to the topic logs `outbox_publish_failed_will_retry` with `error_type=TimeoutError`, which does not name the cause. If the topic is `solace.safety`, services also log `event_metrics_sample_failed` with `error_type=TopicNotFound`, and crisis events do not reach notification-service. The events are kept meanwhile.

1. Which topics exist? The list must hold `solace.safety`:

   ```bash
   docker compose exec -e KAFKA_HEAP_OPTS='-Xms32m -Xmx96m' kafka kafka-topics --bootstrap-server localhost:9092 --list
   ```

2. If one is missing, restart one service that has an event plane. It creates every missing topic with its configured partitions: `docker compose restart analytics-service`. This service is not needed to answer a person in crisis. If its log still shows `kafka_topics_not_ensured`, Kafka refuses it: check the broker.
3. List the topics again, and check that the backlog goes down: `solace_outbox_oldest_pending_seconds`.

**A topic with too few partitions.** The warning `kafka_topic_has_too_few_partitions` names the topic, and in `expected_partitions` how many it needs. No service adds partitions to a topic that exists: do it by hand.

```bash
docker compose exec -e KAFKA_HEAP_OPTS='-Xms32m -Xmx96m' kafka kafka-topics --bootstrap-server localhost:9092 --alter --topic <name> --partitions <n>
```

**A topic that keeps its events for too long.** Every topic with events of users keeps them for 7 days, because an erasure deletes nothing in Kafka (D-24). A service that starts gives a topic with a longer retention these 7 days, and logs `kafka_topic_retention_shortened`. The error `kafka_topic_retention_not_shortened` names the topics where that failed. The service runs all the same and crisis events are not affected, but the events of an erased account stay longer than the 7 days that we promise: tell the owner of the platform, and repair the broker. `error_type` says what it answered; `TopicAuthorizationFailedError` or `ClusterAuthorizationFailedError` means that the services may not change the settings of a topic (`AlterConfigs`). Each service tries again by itself, at the latest after 4 minutes, and writes the line again every time that it fails. So no restart is needed, and it is over when no new line comes.

Keep the small `KAFKA_HEAP_OPTS` in both commands: without it the tool takes the heap size of the broker, and the two do not fit the memory limit of the container.

## CrisisAlertDeliveryFailed

**Meaning.** Within about the last hour, notification-service tried to page a clinician about a crisis and failed on the channel in the mail, or had no clinician to page. A person may still be waiting, also when the failures have stopped. Metric: `solace_crisis_alert_delivery_total{outcome="failed"}`.

**First checks**

1. Is the crisis covered? Compare with `solace_crisis_alert_delivery_total{outcome="delivered"}`. If nothing was delivered, tell the on-call clinical lead now. Check the fallback mailbox (`NOTIFICATION_FALLBACK_ONCALL_EMAIL`) as well. If only the channel `sms` fails, the mail may have arrived: the SMS only goes beside the mail of a CRITICAL page. Check `outcome="delivered",channel="email"` and whether the alert was acknowledged.
2. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="CrisisAlertDeliveryFailed",failing="now"}`: an empty answer means no failure in the last 5 minutes.
3. `docker compose logs --since 75m notification-service`: look for relay errors (login, TLS, refused recipient).
4. Check the status page and the sending limits of the relay in `EMAIL_SMTP_HOST`.
5. Check that at least one clinician is on call.
6. **Until the `RESOLVED` mail comes, look for the next person.** Another page that fails less than 7 minutes after the last one, or during a mail outage, may send no mail. Note the value of `sum by (channel) (solace_crisis_alert_delivery_total{outcome="failed"})` and query it again every few minutes. If it goes up, another page failed: start again at step 1. After a restart of notification-service it starts again from nothing, so any value above 0 is then a new failure.

**Escalate** at once to the on-call clinical lead and the notification owner. Do not wait for the cause.

## CrisisOutboxBacklog

**Meaning.** The oldest event of the service in the mail has waited in its outbox table for more than 2 minutes, so events, crisis events among them, are not reaching Kafka. They are stored, not lost. Metric: `solace_outbox_oldest_pending_seconds`.

**First checks**

1. Kafka and its log: [does it really run](#does-it-really-run)? Is its disk full ([HostDiskUsage](#hostdiskusage))?
2. The log of the service in the mail: look for publish errors.
3. Kafka is healthy, but the log shows `TimeoutError` as the publish error, or `event_metrics_sample_failed` with `error_type=TopicNotFound`? Then the topic is probably missing, and no service creates it again until one restarts: go to [A Kafka topic is missing](#a-kafka-topic-is-missing).
4. Do all services have a backlog (broker problem), or only one (that service)?
5. Who is waiting? Nobody was paged for a crisis event that is still in the outbox. This lists them with the user ids, of every service:

   ```bash
   docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup unsent-events --operator "<your login>"
   ```

   Give the user ids to the on-call clinical lead by phone, never by mail. After about 10 failed tries an event leaves this list for the dead letters, so look there too: [The event was never sent](crisis-escalation.md#the-event-was-never-sent).

**Escalate** to the on-call clinical lead at once if step 5 shows a row that is older than a minute, and after 5 minutes in any case if safety-service, orchestrator-service, therapy-service or diagnosis-service is affected: each of them publishes crisis events. Never delete rows from `event_outbox`.

## NotificationConsumerLag

**Meaning.** Notification-service is more than 10 messages behind on a topic for 5 minutes. Pages arrive late. Metric: `solace_consumer_lag{group="solace-group-notifications"}`.

**First checks**

1. `docker compose ps notification-service`. After a full disk the list can be wrong: [does it really run](#does-it-really-run)? Is `ServiceNotReady` firing for it too?
2. Its log: slow or failing handlers, and mail relay timeouts.
3. Is the lag going down? Query the metric twice, a minute apart.
4. The topic is `solace.safety`? Then this lists who is waiting for a page, with the user ids:

   ```bash
   docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup unsent-events --operator "<your login>"
   ```

   Give the user ids to the on-call clinical lead by phone, never by mail: [The event was never sent](crisis-escalation.md#the-event-was-never-sent).

**Escalate** to the on-call clinical lead if the topic is `solace.safety` or the lag still grows after 10 minutes.

## CrisisConsumerStalled

**Meaning.** For 3 minutes the notification group has not caught up on `solace.safety`, the topic that carries crisis events. One crisis turn is only a few messages, so any lag counts. The consumer may be running and still make no progress.

**First checks**

1. `docker compose logs --since 10m notification-service`: is one message retried again and again?
2. Kafka and Postgres: [does it really run](#does-it-really-run)?
3. Who is waiting? The events are in Kafka, so no alert is open and there is no dead letter. This lists them with the user ids, as `PUBLISHED`:

   ```bash
   docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup unsent-events --operator "<your login>"
   ```

   Give the user ids to the on-call clinical lead by phone, never by mail: [The event was never sent](crisis-escalation.md#the-event-was-never-sent).
4. Restart the consumer: `docker compose restart notification-service`. Unfinished messages are delivered again. Repeat step 3: the list must become empty.

**Escalate** to the on-call clinical lead at once if step 3 shows a row that is older than a minute, or if the lag remains after the restart.

## DLQUnresolved

**Meaning.** The consumer group in the mail gave up on at least one message and stored it in `event_dead_letter`. For `solace-group-notifications` it can be a crisis page that nobody received. Metric: `solace_dlq_unresolved`.

**First checks**

1. Which group is it? For `solace-group-notifications`, assume an undelivered crisis page until you know better.
2. Who is waiting? This lists the dead letters of notification-service and the crisis events of every `outbox:` group, with the user ids:

   ```bash
   docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup dead-letters --operator "<your login>"
   ```

   Give the user ids to the on-call clinical lead by phone, never by mail. What the columns mean: [When delivery fails](crisis-escalation.md#when-delivery-fails-dlq-and-re-drive).
3. The log of the consuming service around the time of the mail shows the event type and the error.
4. Fix the cause. A row with `is_retriable` `t` is handled at its next turn, and needs nothing more. A parked one (`f`) is not tried again, and **while it is there, another dead letter of the same group sends no new alert**, only the hourly repeat. So settle each parked row. The list is of every group; without `--confirm` the other two commands only say what they would do:

   ```bash
   docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.dead_letters list --operator "<your login>"
   docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.dead_letters send-again --id <id> --operator "<your login>" --confirm
   docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.dead_letters close --id <id> --reason by-hand --operator "<your login>" --confirm
   ```

   Send it again once the cause is gone; close it only when its work was done by hand, for a crisis: a clinician has taken the person over. What the commands hold back and what the reasons mean: [Settle a parked dead letter](crisis-escalation.md#settle-a-parked-dead-letter).

A group `outbox:<service>` is not a consumer: that service could not send the event, so it never reached Kafka and nobody received it. safety-service, orchestrator-service, therapy-service and diagnosis-service publish crisis events: for the `outbox:` group of any of them, assume an undelivered crisis page too, until step 2 shows that it is another event. The service sends the event again by itself, so the page comes late; until then only your call reaches the person. If Kafka is healthy, look first for the cause in [A Kafka topic is missing](#a-kafka-topic-is-missing).

**Escalate** to the on-call clinical lead at once for `solace-group-notifications` and for a crisis event in an `outbox:` group, whichever service it is; otherwise to the owner of the service. Never delete the row: it is the only copy of what was missed.

## CrisisAlertsUnacknowledged

**Meaning.** For 20 minutes at least one crisis alert has had no clinician acknowledgement. The page may have been delivered and not read. Metric: `solace_crisis_alerts_unacknowledged`.

**A `RESOLVED` mail is not proof of an acknowledgement.** The alert survives restarts of notification-service, and an outage of up to 6 hours. After a longer outage it resolves although the person may still wait. If `ServiceNotReady notification-service` fired in the meantime, check that a clinician acknowledged the case. The count covers all open cases, so an alert that keeps firing may be about a newer one. An acknowledgement in the last 2 minutes before the alert can still raise it.

**First checks**

1. Phone the on-call clinician, then the clinical lead. Do this first.
2. Is `CrisisAlertDeliveryFailed` firing too? Then the page was not delivered.
3. Can the clinician open the acknowledgement link? Check that user-service, notification-service and Caddy are up.

How a case is paged, paged again and acknowledged: [crisis-escalation.md](crisis-escalation.md).

**Escalate** to the clinical lead at once. Close the case only when a clinician has acknowledged it.

## NoPrimaryOnCall

**Meaning.** For 2 minutes no active clinician has been on call as a primary. Nobody is missed because of this alert alone, but the next crisis page goes only to the clinicians of that patient, if they have some, to the backups and to the fallback mailbox. Metric: `solace_on_call_primaries`, which user-service counts every 30 seconds. A suspended account does not count.

**First checks**

1. Phone somebody who can take the calls now, and put them on call as a primary: [On-call, backup and patients](clinician-onboarding.md#3-on-call-backup-and-patients). The alert ends about 5 minutes later.
2. Until then somebody watches the fallback mailbox (`NOTIFICATION_FALLBACK_ONCALL_EMAIL`).
3. Who took the last one off? The answer of that request had the warning `NO_PRIMARY_ON_CALL`, and the audit trail has the row `admin_oncall_changed` with the admin. Nobody on call can delete their own account.
4. Is this a new stack, or one that was just restored? Then nobody is on call yet: provision the clinicians, or follow [the restore runbook](backup-restore.md).

An empty answer or `NaN` for `solace_on_call_primaries` means that user-service could not count, not that there is nobody: look for `on_call_cover_unknown` in its log, and ask `GET /api/v1/users/on-call-clinicians`.

**Escalate** to the on-call clinical lead at once if nobody can take the calls.

## CrisisEventPublishFailures

**Meaning.** The service in the mail could not hand an event to Kafka at least once within about the last hour. The event may be a crisis event. Metric: `solace_event_publish_failures_total`.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="CrisisEventPublishFailures",failing="now"}`: an empty answer means no failure in the last 5 minutes. Do step 3 in both cases.
2. Kafka and its log: [does it really run](#does-it-really-run)? If it does, check the topics too: [A Kafka topic is missing](#a-kafka-topic-is-missing).
3. The log of the service since the first failure: is the event still in the outbox, waiting for the next attempt, or was it dropped?
4. Watch `CrisisOutboxBacklog`: a lasting broker outage raises that alert next.
5. The database: [does it really run](#does-it-really-run)? `docker compose ps` alone can call a dead one healthy. The service must write the event to its outbox before Kafka can get it. **Do not stop, restart or redeploy orchestrator-service or safety-service while the database is down, nor therapy-service or diagnosis-service.** They hold the crisis events that they could not store in memory only, try again, and lose them when they stop. Bring the database back first. `up -d --force-recreate` on a running stack takes the database away before it stops them, so [stop the services in order](deploy.md#stop-the-services-in-order) before it.
6. After a database outage, search the logs of these four services since its start, before you recreate a container (that deletes its log):
   - `safety_crisis_record_lost`, `safety_crisis_record_retry_full`, `orchestrator_crisis_publish_retry_abandoned` and `orchestrator_crisis_publish_retry_full`, and in therapy-service and diagnosis-service `therapy_crisis_publish_retry_abandoned`, `therapy_crisis_publish_retry_full`, `diagnosis_crisis_publish_retry_abandoned` and `diagnosis_crisis_publish_retry_full`: each line is a crisis that was not recorded or not sent, so perhaps nobody was paged for it. Tell the on-call clinical lead at once, by phone; the line has the turn and the user id.
   - `safety_assessment_publish_failed` in safety-service: the event of a check could not be stored. For a check at ELEVATED it is tried again until it is stored, and nobody is missed unless `safety_assessment_publish_retry_abandoned` (the service stopped first) or `safety_assessment_publish_retry_full` follows. Such a line is no lost page: the monitoring summary for the clinicians leaves a person out. Give the user id and the time to the clinical lead by phone the same day.
   - `orchestrator_usage_event_lost` and `orchestrator_usage_events_dropped`, `therapy_intervention_event_lost`, and `orchestrator_kafka_bridge_error` or `therapy_kafka_bridge_error` with an `event_type` that begins with `session`, `message` or `intervention`: only a count for the analytics reports is lost. Nobody was to be paged for it. But the same database holds the crisis events, so go on with the other lines.
   - `safety_manual_escalation_failed` in safety-service: a person or a service has asked for a clinician and was told that it may not have worked. The line has the user id. Tell the on-call clinical lead, unless the table `crisis_alerts` has its `correlation_id` in the column `correlation_ids`.
   - **Finding none of these lines does not prove that nobody was missed.** A service writes them only when it stops in order or its queue is full. If one of these services was killed (out of memory, `docker kill`, a crash of the host) or you do not know how it stopped, treat every `safety_crisis_record_failed`, `orchestrator_crisis_event_publish_failed`, `therapy_crisis_event_publish_failed` and `diagnosis_crisis_event_publish_failed` line since the start of the outage as possibly not paged. Look for its `correlation_id` in the column `correlation_ids` of the table `crisis_alerts`. If it is not there, phone the on-call clinical lead as above.

**Escalate** to the on-call clinical lead if the service is safety-service, orchestrator-service, therapy-service or diagnosis-service, and step 1 still names it 10 minutes after the first mail or step 3 shows a dropped event. Tell the owner of the service otherwise.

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
| `solace_on_call_primaries` | `NoPrimaryOnCall` | user-service |

**First checks**

1. Is the exporting service up? If `ServiceNotReady` fires for it, work on that first.
2. If it is up, look for the metric in its `/metrics` answer. If it is absent, the last deploy renamed or dropped it: roll back, or fix the rule and the service together. For `solace_consumer_lag`, first search the service logs for `event_metrics_sample_failed` with `error_type=TopicNotFound`: Kafka has no topic `solace.safety`, so crisis events do not reach notification-service. Go to [A Kafka topic is missing](#a-kafka-topic-is-missing).
3. Until the metric is back, check by hand what the blind alert watches: open crisis cases, or the notification and safety logs.

**Escalate** to the on-call clinical lead if crisis cases cannot be watched by hand, and to the owner of the exporting service.

## ServiceNotReady

**Meaning.** For 2 minutes Prometheus could not scrape the service, or a critical readiness check failed. Metrics: `up{job="solace-services"}` and `solace_service_ready`.

**First checks**

1. `docker compose ps <service>` and its log. After a full disk the list can be wrong: [does it really run](#does-it-really-run)?
2. If it is up, query `solace_readiness_check_ok{service="<service>"} == 0`. It names the failing check, for example Postgres, Redis or Kafka.
3. Do several services fail together? Then look at the shared dependency.
4. Is notification-service down? Then nobody is paged, and the crises that the other services find wait in Kafka. Find out who waits: with `crisis_lookup` while its container runs ([The event was never sent](crisis-escalation.md#the-event-was-never-sent)), else [with psql](crisis-escalation.md#when-no-notification-container-runs).

**Escalate** to the on-call clinical lead at once if safety-service, orchestrator-service or notification-service is down: people in crisis may get no answer, or no clinician is told. Otherwise tell the owner of the service.

## ContainerUnhealthy

**Meaning.** One of two things happened to the service in the mail. Its process is a new one since at most 15 minutes: it hung and autoheal restarted it, it crashed and Docker restarted it, or somebody deployed it. Or one of its background tasks has ended, and autoheal is about to restart it. Metrics: `process_start_time_seconds` and `solace_background_task_up`.

Autoheal restarts an app service after about 1 minute of failed `/live` checks. The service gets 60 seconds to finish and is then killed; orchestrator-service gets 185 seconds, because it has more to put away. A hung one needs them all, so it starts again about 2 to 3 minutes after it hung (orchestrator-service: 4 to 5 minutes), and then has to come up. You can end that wait for orchestrator-service: when the log of autoheal says `Restarting container now` for it and the log of the service itself has stopped, the process hangs and puts nothing away any more. Then `docker compose kill orchestrator-service` lets Docker start it again at once; go on with step 5 below. When several services hang, they are restarted side by side, and none waits for another. Prometheus cannot scrape a hung process, so for a hang this mail comes after the restart, and [ServiceNotReady](#servicenotready) may come first.

**A deploy or a restart by hand raises it too**, once for each service that was recreated, and it ends about 20 minutes later. Silence it for the planned time, before you start:

```bash
docker compose exec alertmanager amtool --alertmanager.url=http://localhost:9093 silence add alertname=ContainerUnhealthy --duration=45m --author="<your name>" --comment="planned deploy"
```

**First checks**

1. Was it a deploy? Then check `docker compose ps`: every service must be `healthy`. That is all, unless the disk was full since: then the list can call a dead service healthy ([does it really run](#does-it-really-run)?).
2. `docker compose logs autoheal`: a line `found to be unhealthy - Restarting container now` names the container and the time. No such line: the process ended by itself, so look for the cause at the end of its log.
3. The log of the service before the restart (`docker compose logs --since 30m <service>`): `background_task_exited` names a task that ended. If the log just stops, it hung.
4. Is it a loop? More than one restart in the log of autoheal means that the cause is still there. If the service only needs longer than 3 minutes to start, or the loop makes things worse, stop the restarts: `docker compose stop autoheal`. Start it again afterwards with `docker compose up -d autoheal`; until then a service that hangs stays hung.
5. safety-service, orchestrator-service, therapy-service and diagnosis-service hold in memory the crisis events that they could not store yet, and a process that hung or was killed lost them. For each of these four do step 6 of [CrisisEventPublishFailures](#crisiseventpublishfailures).

Autoheal restarts only the unhealthy app services (label `solace.autoheal`) of its own compose project, never those of a second stack on the host, and never Postgres, Redis or Kafka. It asks Docker again right before each restart, and leaves a service alone that has recovered, is stopped or paused, or got a stop signal within the last 90 seconds (orchestrator-service: 215 seconds). The log then says `leaving it alone`. A line `the restart failed` means that Docker or the proxy refused; autoheal tries again 10 seconds later, or after 90 seconds (orchestrator-service: 215) if the service had already got its stop signal.

**Before you stop, remove or redeploy a service that hangs, or the whole stack while one hangs, stop autoheal.** Docker does not take back a restart that has begun: it would start the service again after your stop. This command returns when no restart is running any more: at once if there is none, else after 4 minutes at most:

```bash
docker compose stop autoheal && docker compose stop <service>
```

Do the same when you give a stop more time than usual (`stop -t`). Afterwards look at `docker compose ps` (after a full disk: does it [really run](#does-it-really-run)?), and start autoheal again: `docker compose up -d autoheal`.

**Escalate** to the on-call clinical lead at once if safety-service, orchestrator-service, therapy-service, diagnosis-service or notification-service was restarted more than once, or if step 5 finds an event. Otherwise tell the owner of the service.

## RateLimitBackendErrors

**Meaning.** Within about the last hour, the service in the mail could not reach Redis to count requests. It may work again by now. While Redis is away, login and the other auth routes answer 503, and all other routes, chat included, run without a limit (D-26). Metrics: `solace_rate_limit_backend_errors_total`, and `solace_ws_limiter_errors_total` for the messages over a WebSocket.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="RateLimitBackendErrors",failing="now"}`: an empty answer means no failure in the last 5 minutes.
2. Redis and its log ([does it really run](#does-it-really-run)?): memory, disk, a refused password.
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

## LlmAnswersLost

**Meaning.** The service in the mail got no usable answer from the language model 5 times or more within half an hour. Users get fixed replies instead. The crisis lexicon, the pages and the crisis resources do not need the model and go on, but the second crisis check is weaker: a crisis in words that the lexicon does not know can be missed. An LLM that is switched off on purpose does not count. Metric: `solace_llm_fallback_total`.

| `reason` | Meaning |
|---|---|
| `setting_refused` | The model refuses a setting that we send, so no request succeeds. The log line `llm_setting_refused_by_model` names the variable and what to set. |
| `truncated` | The reply was cut: there was no room, or a model that thinks spent it on its reasoning. |
| `stopped` | A filter, a guardrail or a refusal of the model ended the reply. |
| `timeout`, `provider_error` | Bedrock was too slow, or answered with an error. `diagnosis-service` waits 7 seconds at the most for a whole turn, so it can be the only one that is named: its log then has `assessment_timeout` or `symptom_extraction_timeout`. |
| `empty_response`, `empty`, `invalid_response` | The reply had no text, or could not be read. |
| `error` | A fault in our own code around the call. The field `error_type` in the log of the service names it. |
| `disabled`, `not_configured`, `unavailable` | The LLM is switched off or has no model. This alert does not count them. `therapy-service` writes `unavailable` for both, and `diagnosis-service` and `personality-service` do not count it at all. |

**First checks**

1. Which reason, and is it one service or all? `sum by (service, reason) (increase(solace_llm_fallback_total[30m]))`.
2. `setting_refused`: do what the line `llm_setting_refused_by_model` in the log of the service says, and restart the service. `/ready` names the setting under `llm` until a request succeeds.
3. `truncated`: raise `BEDROCK_REASONING_TOKENS`, or set `BEDROCK_EFFORT=low` for a model that has effort levels; for `safety-service` also `LLM_ASSESSOR_MAX_TOKENS`.
4. `timeout` and `provider_error`: the field `error_code` of the line `llm_generation_failed`, and the AWS Health Dashboard for Bedrock. A new model or a new model id needs the model check of `infrastructure/aws-staging/DEPLOY.md` (0.4).

**Escalate** to the platform owner. Tell the clinical lead too when `safety-service` or `orchestrator-service` is named: until it is repaired only the lexicon looks for a crisis.

## MemoryWritesFailing

**Meaning.** The service in the mail could not write more than 5 messages of chats to memory-service within 15 minutes. People get their answers, and crisis pages are not affected, but these messages are missing in every later chat and in the summaries. Nothing writes them again. The mail stays `FIRING` for an hour after the last such quarter of an hour. Metric: `solace_orchestrator_memory_write_failures_total`.

**First checks**

1. The log of orchestrator-service: `memory_write_failed` has the `error_type`, an HTTP status or the kind of the error, and no user.
2. `docker compose ps memory-service`, and its log at the same time. After a full disk the list can be wrong: [does it really run](#does-it-really-run)? Is [ServiceNotReady](#servicenotready) firing for it? Then work on that first.
3. `HTTP 401` or `HTTP 403`: the two services do not know each other's keys, for example because only one of them was recreated after a rotation ([secrets runbook](secrets.md#change-a-secret-on-a-running-stack)). After an upgrade: were memory-service and orchestrator-service started together ([Upgrade](deploy.md#upgrade))?

**Escalate** to the owner of memory-service the same day.

## CrisisResourcesLocaleFallback

**Meaning.** Within about the last hour, the service in the mail showed somebody on the crisis path the generic crisis resources (the local emergency number and an international directory), because their locale has no resources that a clinician verified. Only `en-US` has them today (D-29). It is a warning: the person was answered, and clinicians are paged as usual. The locale itself is not in the metric or the mail. Metric: `solace_crisis_resources_fallback_total`.

| `reason` | Meaning |
|---|---|
| `unsupported_locale` | The profile names a locale without verified resources: a user from outside the pilot country reached the crisis path. |
| `unknown_locale` | The locale is missing or malformed. Repeated, it is a defect. |

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="CrisisResourcesLocaleFallback",failing="now"}`: an empty answer means that nobody was shown them in the last 5 minutes.
2. How often? `sum by (service, reason) (solace_crisis_resources_fallback_total)`.
3. `unknown_locale`: search the log of the service for `crisis_resources_locale_fallback`, and look for a change in how the locale is passed on.

**Escalate** `unsupported_locale` to the product owner and the clinical lead in working hours: they decide who may join the pilot (D-31) and whether the locale gets its own resources. Send `unknown_locale` to the owner of the service.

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

## Finding logs

Alloy copies the lines of the nine app services, `migrate` and `alertmanager` to Loki, which keeps them for 31 days, also after a container is replaced. When they need more than 6 GB (`LOKI_KEEP_MB`), the oldest go earlier, and the log of Loki says so (`keep-size`). The 6-year audit trail is not in these logs: it is the table `audit_events` in Postgres. The lines of postgres, kafka, redis, caddy and the monitoring containers are **not** copied (they can hold statement text or a one-time token); read those with `docker compose logs <service>`, which loses them when the container is replaced, and keeps only the last 30 MB of each service.

Each line has two labels, `service` and `container`. Search for an id or an event name inside the line. Ask in Grafana (Explore, data source Loki), or on the host, after [Set up](#set-up):

```bash
docker compose exec grafana curl -sG http://loki:3100/loki/api/v1/query_range --data-urlencode 'query={service="safety-service"} |= "safety_crisis_record_lost"' --data-urlencode since=24h --data-urlencode limit=1000
# one request through all services
docker compose exec grafana curl -sG http://loki:3100/loki/api/v1/query_range --data-urlencode 'query={service=~".+"} |= "<request id>"' --data-urlencode since=24h --data-urlencode limit=1000
```

**An answer holds at most `limit` lines, and does not say when others are missing.** So count them. When there are as many as `limit`, a shorter `since` shows the same newest lines again, and the oldest line that you see is no place to go on from: newer ones can be missing too. Ask for the time in parts: in the place of `since` give `start=` and `end=`, in UTC as `2026-12-25T09:30:00Z`, and make each part shorter until fewer than `limit` lines come. Only an answer that begins with `{"status":"success"` is one: an error or an empty answer does not mean that there are no lines. It often means that they were too much for one answer, more than 4 MB or more than a minute of reading: make the part shorter then too, and do not raise `limit`. In Grafana set the time range in the same way. The block in point 3 of [Before the services start again](backup-restore.md#before-the-services-start-again) does this by itself: put your own query and start into it.

**Lines from more than about 2 and a half hours ago can be missing while Loki holds them only in memory**, for up to half an hour after they came: after a long stop of the stack, or when Alloy catches up after an outage. Loki also finds nothing old while it still starts. So wait for it, and have it write them to its disk before you search:

```bash
until docker compose exec -T grafana curl -fsS http://loki:3100/ready < /dev/null; do sleep 5; done
docker compose exec -T grafana curl -fsS -X POST http://loki:3100/flush < /dev/null && sleep 10 &&
  docker compose exec -T grafana curl -fsS http://loki:3100/metrics < /dev/null | grep -cE '^loki_ingester_(chunks_flush_failures_total|flush_queue_length) 0$' | grep -x 2 && echo "flush=done"
```

It is safe to repeat. Search only after `flush=done`. Without it Loki could not write some of the lines, since it started or just now, although `/flush` itself gives no error: `docker compose logs --tail 20 loki` says why. Make room on the disk when it is full, and only then `docker compose restart loki`, and repeat the block.

A line holds user and session ids. Do not copy it into a mail, a ticket or a chat that is not meant for patient data.

Loki has no login and publishes no port. It is on the network `logs`, with Alloy, Grafana, Prometheus and Alertmanager only: whoever reaches it can read every line and stop it, so put nothing else on that network. Limits of the copy:

- A container that ends for good within about 10 seconds of its start (a `migrate` that fails at once) is not copied: `docker compose logs migrate`.
- While Loki is down, Alloy tries without end and reads on from where it stopped when Loki is back. While Alloy is down, nothing is read, and it reads on from there too. Three kinds of lines are lost all the same:
  - The lines of a container that was removed meanwhile. They are nowhere.
  - The lines that Docker rotates away meanwhile, also of a container that is still running: staging and production keep 3 files of 10 MB for each service. When a service writes more than 10 MB while Loki is down, some of its lines can be missing in Loki, with no error and no metric; `docker compose logs <service>` may still have them. When it writes more than 30 MB while Loki or Alloy is down, the oldest are gone there too.
  - The few lines that Alloy had already read (at most about 1 MiB), when Alloy itself stops while Loki is down. `docker compose logs <service>` still has those until the container is replaced or Docker rotates them away.
- A line that arrives more than an hour late fires no alert: after [LogPipelineDown](#logpipelinedown), search for the events of the [alerts on log lines](#finding-logs) yourself.
- The alerts read JSON lines, which staging and production always write. A dev service with debug on writes plain text and fires none.

### From a line to a person

Some lines name no user. A line that was written inside a request also holds `request_id`, `correlation_id` and `turn_id`, and the services pass these on to each other. A line without them was not written for one request.

1. Search the `request_id` through all services: `{service=~".+"} |= "<request id>"`. `chat_request_received` (orchestrator) and `safety_check_requested` (safety) hold the `user_id` of the turn.
2. Nothing? The message can have come over a WebSocket. All lines of one socket have the same `correlation_id`: `{service=~".+"} |= "<correlation id>"`. `websocket_connected` holds the `user_id` and the `session_id`.
3. Still nothing, or the line is older than 31 days: ask the audit trail, which has a row for each turn. `subject_user_id` is the person; when it is empty, `actor_id` is who asked.

   ```bash
   docker compose exec postgres psql -U postgres -d solace -c "SELECT occurred_at, writer_service, action, subject_user_id, actor_id FROM audit_events WHERE request_id = '<request id>' OR correlation_id = '<correlation id>' ORDER BY occurred_at"
   ```

Refused messages have rows that name the user directly: [RefusedMessageNotScreened](#refusedmessagenotscreened), [RefusedMessageNotPaged](#refusedmessagenotpaged) and [RefusedMessagesLeftAtStop](#refusedmessagesleftatstop) have the query. With a user id, go on with [From a user id to help](#from-a-user-id-to-help).

If no step gives a user, tell the clinical lead so, with the time of the line, the service, `error_type` or `reason`, and the ids of the line. Do not wait with the call until you have a name.

### From a user id to help

1. Phone the on-call clinical lead first and give the user ids by voice, with the time and what is not known: whether the message was a crisis at all. Never write an id into a mail or a ticket.
2. Was somebody told already? The open alerts show the user ids that have a page: `open-alerts` in the [crisis runbook](crisis-escalation.md#acknowledging-a-crisis-alert). An alert that was opened before the message says nothing about the message.
3. How to reach the person: `GET https://auth.<DOMAIN>/api/v1/users/<user id>` with the login of a clinician (second factor included) shows name, e-mail address and time zone, no phone number. It answers a clinician who is assigned to the person, or who has acknowledged a crisis alert of theirs in the last 72 hours. Everybody else gets a 403, admins too. Is nobody assigned? An admin assigns the clinician who takes over: [clinician onboarding](clinician-onboarding.md).
4. That clinician decides what to do and records it. No page goes out for such a message by itself, and nothing in the system reminds anybody of it: ask the clinical lead to confirm that somebody has taken over each user id.

## LogPipelineDown

**Meaning.** Alloy or Loki is down, Alloy cannot ask Docker for the containers, Loki does not take the lines, Loki cannot write to its disk, or Loki cannot evaluate its rules. While this lasts, none of the alerts on log lines can fire, so a lost crisis record would go unnoticed.

**First checks**

1. `docker compose ps -a alloy loki docker-socket-proxy` (without `-a` a container that has stopped is left out; after a full disk ask whether it [really runs](#does-it-really-run)), then `docker compose logs --tail 50 alloy loki`.
2. Is the disk full ([HostDiskUsage](#hostdiskusage))? Loki then still takes every line, but holds them in memory only. **Free the disk before you restart Loki or the host:** then Loki keeps what it took. After a restart with a full disk the lines since then are gone, and Alloy does not send them again. Docker writes the logs of the containers to the same disk, so lines from the time when it was full can be missing everywhere: go through step 4 in any case.
3. After it is back, search for the time of the outage: `{service=~".+"} |~ "crisis_record_lost|crisis_record_retry_full|publish_retry_abandoned|publish_retry_full|crisis_screen_failed|refused_message|crisis_event_not_published|crisis_event_build_failed|publish_retry_error|therapy_crisis_not_kept|therapy_user_risk_not_kept|orchestrator_risk_not_reported|user_pii_unreadable|care_team_patient_unreadable|erased_account_sessions_not_revoked|kafka_topic_retention_not_shortened|consent_claim_unavailable|erasure_not_confirmed|erasure_repeat_"` ([Finding logs](#finding-logs)). Alloy needs a few minutes to catch up, so search again after 10 minutes, and have Loki write to its disk before each search (the block that ends with `flush=done`, in the same section). **An empty answer is no proof**, also when no container was restarted or replaced. Always search the containers too: `docker compose logs --since <start of the outage> | grep -E "<the same words>"`. A line that you find may send no mail any more: do what the section of its alert says.
4. Which lines are gone from the containers as well? This prints the time (UTC) of the oldest line that Docker still has of each service, also of one that has stopped, and nothing of the line:

   ```bash
   for s in $(docker compose config --services); do echo "$s $(docker compose logs -t --no-log-prefix "$s" | head -n 1 | cut -c1-19)"; done
   ```

   No time means that the service has no container any more, or that nothing of it is left. If the time is later than the start of the outage, the container was replaced, or it wrote more than 30 MB since and Docker rotated the older lines away. Those that did not get to Loki in time are nowhere, so no search can show them. Ask the clinical lead to look at the crisis alerts of the whole outage if one of these is so for one of the nine app services, if the disk was full, or if the outage lasted more than an hour.

**Escalate** to the platform owner at once, and to the clinical lead if the outage lasted more than an hour.

## CrisisRecordLost

**Meaning.** The safety service detected a crisis and could not keep its record (`safety_crisis_record_lost`): it was stopping, and the record that was still waiting is gone. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "safety_crisis_record_lost"` ([Finding logs](#finding-logs)). The line holds `user_id` and `correlation_id` (the id of the turn), but no session.
2. Give the user id and the time of each line to the on-call clinical lead, who looks after the person and records the case by hand.
3. Is the database down? Do not stop or redeploy safety-service, orchestrator-service, therapy-service or diagnosis-service while it is: each holds in memory the crises that it could not store.

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## CrisisRecordRetryFull

**Meaning.** The safety service detected a crisis, could not record it, and its retry queue is full (`safety_crisis_record_retry_full`). The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "safety_crisis_record_retry_full"` ([Finding logs](#finding-logs)). The line holds `user_id` and `correlation_id` (the id of the turn), but no session.
2. Give the user id and the time of each line to the on-call clinical lead, who looks after the person and records the case by hand.
3. Look for the database fault: `safety_crisis_record_failed` lines. Do not restart the service while records wait.

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## CrisisPublishRetryAbandoned

**Meaning.** The orchestrator, therapy or diagnosis service stopped while a crisis event was still not in the outbox (`<service>_crisis_publish_retry_abandoned`). The event is lost: nobody is paged for it. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "publish_retry_abandoned"` ([Finding logs](#finding-logs)). The line holds `user_id`, `session_id`, `correlation_id` (the id of the turn) and `event_id`.
2. Give user and session of each line to the on-call clinical lead.
3. Look for the reason of the failed publishes: [CrisisEventPublishFailures](#crisiseventpublishfailures).

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## CrisisPublishRetryFull

**Meaning.** The retry queue of a service is full, and a crisis event was not taken (`<service>_crisis_publish_retry_full`): nobody is paged for it. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "publish_retry_full"` ([Finding logs](#finding-logs)). The line holds `user_id`, `session_id`, `correlation_id` (the id of the turn), `event_id` and `pending` (how many wait).
2. Give user and session of each line to the on-call clinical lead.
3. Fix the database or Kafka: [CrisisEventPublishFailures](#crisiseventpublishfailures).

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## CrisisPublishRetryBroken

**Meaning.** The task that sends waiting crisis events again breaks with an error of its own (`<service>_crisis_publish_retry_error`). The events stay in memory and each second there is another try, but as long as every try breaks, none of them goes out and nobody is paged for them. They are lost when the service stops. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "publish_retry_error"` ([Finding logs](#finding-logs)). The line holds `error_type` and names no user and no turn. Nothing leads from it to a person.
2. The events that wait are those whose first try failed: `{service=~".+"} |= "_crisis_event_publish_failed"`, in the same service, since it started. These lines hold `user_id`, `session_id` and `correlation_id` (the id of the turn). An event with a later line `_crisis_event_emitted` and the same `correlation_id` has gone out. Give the user ids of all others to the on-call clinical lead ([From a user id to help](#from-a-user-id-to-help)).
3. **Do not stop, restart or redeploy the service** before the clinical lead has these user ids.
4. One line and no more of them: the next try worked. Then look for `failing="now"`, and find the cause in working hours.

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told. Tell the platform owner too: this is a fault in the code.

## CrisisEventNotPublished

**Meaning.** The orchestrator found a crisis and could not make the event that pages a clinician, or has nothing to send it with (`orchestrator_crisis_event_build_failed`, `orchestrator_crisis_event_not_published`). It does not try again: nobody is paged by the orchestrator for this message. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |~ "orchestrator_crisis_event_(not_published|build_failed)"` ([Finding logs](#finding-logs)). The line holds `user_id`, `turn_id`, and `reason` or `error_type`.
2. Give the user id and the time of each line to the on-call clinical lead ([From a user id to help](#from-a-user-id-to-help)). The safety service sees most messages too and may have paged for the same turn: `{service="safety-service"} |= "<turn_id>"` then shows `safety_crisis_recorded`. Do not wait for this.
3. `not_published` means that the service runs without its event plane, which staging and production refuse at the start: every crisis is lost until it is restarted with one. `build_failed` is a fault in the code or in the data of one message.

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## CrisisWatchNotKept

**Meaning.** A message at risk came for a therapy conversation that could not be read or was gone, and the therapy service could not remember its risk either (`therapy_crisis_not_kept`). Or the risk of a message could not be given to the record of the person, which every conversation of theirs reads (`therapy_user_risk_not_kept`): then the conversation itself still has it, and their other ones do not. Or the orchestrator, which answers a crisis itself, could not tell therapy-service of it (`orchestrator_risk_not_reported`): a HIGH or CRITICAL risk then reaches therapy with the next message of that chat, an ELEVATED one does not. For a message at HIGH or CRITICAL the page was sent before. What is lost is the time of extra care after it: the next messages of the person are read as if nothing had happened. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |~ "not_kept|risk_not_reported"` ([Finding logs](#finding-logs)). The line holds `error_type`, that of a forgotten conversation also `session_id`, and the `request_id` and `turn_id` of the message. It names no user.
2. Take its `request_id` and go [from the line to the person](#from-a-line-to-a-person).
3. Check that a page went out for the turn ([crisis runbook](crisis-escalation.md#acknowledging-a-crisis-alert)). There is none for a message at ELEVATED: tell the clinical lead then.
4. Why could the conversation not be read? Check Redis and Postgres.

**Escalate** to the on-call clinical lead, and to the platform owner if more lines follow.

## CrisisScreenFailed

**Meaning.** A text could not be screened for crisis (`crisis_screen_failed`; `error_type` says why). The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "crisis_screen_failed"` ([Finding logs](#finding-logs)). The line holds `error_type`. In the memory service it also holds `user_id`, `session_id`, `record_id` and `lexicon_version`. In the orchestrator, therapy and diagnosis it names no user.
2. For a line without a user, take its `request_id` and go [from the line to the person](#from-a-line-to-a-person).
3. In the orchestrator, therapy and diagnosis the turn goes on as a crisis; check that a page went out. In the memory service the record is left out of the crisis history until it is screened again.
4. Records that the memory service could not screen are screened again by the service itself, once at each of its starts. Fix the fault, then restart it: `docker compose restart memory-service`.
5. See what the pass did: `{service="memory-service"} |~ "crisis_rescreen_finished|crisis_rescreen_stopped|crisis_rescreen_user_failed|crisis_rescreen_record_failed"`. `crisis_rescreen_finished` ends a pass and holds its counts: `users` looked at, `unscreened` records found, of them `marked` as crisis content, `cleared`, and `left` as they were, plus `unreadable` records, `failed_records` and `failed_users`. It is done when `left`, `unreadable`, `failed_records` and `failed_users` are 0. A record stays `left` when the screen still fails on it (`crisis_screen_failed` names it), or when it is a fact whose message is gone, so that nothing can clear it. `crisis_rescreen_record_failed` names a record that could not be read again or written, and the pass goes on with the next one. For a fact this happens when any record of its session cannot be read: `memory_row_unreadable` just before it names that record (`row_id`). A restart helps only when the cause is gone, such as a database that was away or an encryption key that was missing. When the stored value itself is damaged, the fact stays as it is, and `failed_records` does not go back to 0; everything else is screened all the same. `crisis_rescreen_stopped` means that the pass broke off; restart the service again.
6. Only the stored records are screened again. A session summary that was made during the fault keeps its crisis sentence.

**Escalate** to the on-call clinical lead, and to the platform owner if more lines follow.

## RefusedMessageNotScreened

**Meaning.** A chat message was refused because its user had sent too many, and it was also not screened for crisis (`chat_refused_message_not_screened`, `rate_limit_refused_message_not_screened`). The user saw the crisis resources, and nobody was paged. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the lines: `{service=~".+"} |= "refused_message_not_screened"` ([Finding logs](#finding-logs)). The line holds `reason` or `service`, for a failed screen also `error_type`, and the `request_id` and `correlation_id` of the refused request. It names no user. Note the time of the first and of the last line (UTC).
2. The audit trail names the person. Put in the two times:

   ```bash
   docker compose exec postgres psql -U postgres -d solace -c "SELECT occurred_at, subject_user_id, details->>'reason_code' AS reason, details->>'count' AS requests, request_id FROM audit_events WHERE event_type = 'phi_write' AND writer_service = 'orchestrator-service' AND details->>'reason_code' IN ('not_screened_no_place', 'not_screened_failed') AND occurred_at BETWEEN timestamptz '<time of the first line>' - interval '2 minutes' AND timestamptz '<time of the last line>' + interval '5 minutes' ORDER BY occurred_at"
   ```

   `subject_user_id` is the person. A user has at most one row a minute for each reason, and `requests` says how many refused requests it stands for, not how many messages: a batch is one request and can hold up to 10. The lines of a flood have fewer rows, and only one of them has the `request_id` of its line. The row for the rest of a flood comes up to a minute after them, so ask again two minutes after the last line.
3. No row for a line? Then either the trail could not be written: `audit_write_failed` at the same time ([AuditWriteFailures](#auditwritefailures)). Or, for `rate_limit_refused_message_not_screened`, the time was over before the service knew who the caller was. Look for other requests of the same client ([From a line to a person](#from-a-line-to-a-person)), or list who was chatting just before: `{service="safety-service"} |= "safety_check_requested"` for the 10 minutes before the line. The user ids with the most lines are the likely ones. Say that they are a guess.
4. The message is not kept anywhere. Give the clinical lead the user ids and the time: [From a user id to help](#from-a-user-id-to-help). `not_screened_no_place` (in the log `too_many_screens`) is a flood; `not_screened_failed` is a fault of the screen itself, for the platform owner.

The reason `not_screened_no_message` in the same table is another case, for which no mail comes: a request to the chat whose body could not be read or held no message. Above the rate limit that is also a body that was too large or too slow; below it, one that is no JSON (422 or 400), that was cut off, or that has no message (422). `status_code` in `details` is the answer. A body that says that it is over 1 MiB gets a 413 below the rate limit before the service knows who sent it: it leaves no row and no line of this kind.

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## RefusedMessageNotPaged

**Meaning.** The orchestrator refused a message (too many of them, no consent, a conversation that is not the user's, a frame or a body that is not valid) and the search in it or its page failed (`orchestrator_refused_message_not_paged`, `orchestrator_refused_message_screen_failed`). It may have been a crisis, and nobody was paged for it. It does not try again. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the lines: `{service=~".+"} |~ "orchestrator_refused_message_(not_paged|screen_failed)"` ([Finding logs](#finding-logs)). The line holds `error_type`, `turn_id`, and the `request_id` and `correlation_id` of the request. It names no user. Note the time of the first and of the last line (UTC).
2. The audit trail names the person. Put in the two times:

   ```bash
   docker compose exec postgres psql -U postgres -d solace -c "SELECT occurred_at, subject_user_id, details->>'reason_code' AS reason, details->>'count' AS failures, request_id FROM audit_events WHERE event_type = 'phi_write' AND writer_service = 'orchestrator-service' AND details->>'reason_code' IN ('not_paged', 'not_screened_failed') AND occurred_at BETWEEN timestamptz '<time of the first line>' - interval '2 minutes' AND timestamptz '<time of the last line>' + interval '5 minutes' ORDER BY occurred_at"
   ```

   `subject_user_id` is the person. A user has at most one row a minute for each reason, and `failures` says how many failed searches and pages it stands for. One can be for a whole batch, which holds up to 10 messages. `not_paged` means that the message was screened and its page failed, also when it called for none.
3. `orchestrator_refused_message_screen_failed` has no such row. Take its `request_id` and go [from the line to the person](#from-a-line-to-a-person): the trail has a row when the user was shown the crisis resources.
4. The message is not kept anywhere. Give the clinical lead the user ids and the time: [From a user id to help](#from-a-user-id-to-help).

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## RefusedMessagesLeftAtStop

**Meaning.** The orchestrator stopped while refused messages were still being screened, or their pages sent (`chat_refused_messages_left_at_stop`). The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "chat_refused_messages_left_at_stop"` ([Finding logs](#finding-logs)). The line holds `tasks` and nothing else: no user, no turn and no request. Nothing leads from it to a person; the time of the line does. `tasks` counts pieces of work. One message can have three, and a socket that was closing is one too, so `tasks` is no number of messages.
2. The audit trail names each person. Put in the time of the line, twice:

   ```bash
   docker compose exec postgres psql -U postgres -d solace -c "SELECT occurred_at, subject_user_id, details->>'reason_code' AS reason, details->>'count' AS requests, request_id FROM audit_events WHERE event_type = 'phi_write' AND writer_service = 'orchestrator-service' AND details->>'reason_code' IN ('not_screened_stopped') AND occurred_at BETWEEN timestamptz '<time of the first line>' - interval '2 minutes' AND timestamptz '<time of the last line>' + interval '5 minutes' ORDER BY occurred_at"
   ```

   There is one row for each user (`subject_user_id`), and `requests` says how many of their requests were left, not how many messages: a batch is one request and can hold up to 10. How many messages they were is not stored, so tell the clinical lead "at least". No row at all means that no message was left, or that the trail could not be written: look for `audit_write_failed` at the same time.
3. Nothing in the trail, but `audit_write_failed` in the log? List who was chatting in the 10 minutes before the stop: `{service="safety-service"} |= "safety_check_requested"`. Say that these are a guess.
4. Give the clinical lead the user ids and the time of the stop: [From a user id to help](#from-a-user-id-to-help). The messages are not kept anywhere.

**Escalate** to the on-call clinical lead at once: a person in danger may be waiting and nobody was told.

## UserPiiUnreadable

**Meaning.** The user service cannot read encrypted details of a user (`user_pii_unreadable`): they can be missing from a crisis page. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "user_pii_unreadable"` ([Finding logs](#finding-logs)). The line holds `user_id` and `field`.
2. Was an encryption key rotated or retired? [secrets runbook](secrets.md).

**Escalate** to the platform owner at once, and tell the clinical lead which users are affected.

## CareTeamPatientUnreadable

**Meaning.** A patient of a care team cannot be read (`care_team_patient_unreadable`): the clinician does not see them. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "care_team_patient_unreadable"` ([Finding logs](#finding-logs)). The line holds `user_id`, the patient.
2. Was an encryption key rotated or retired? [secrets runbook](secrets.md).

**Escalate** to the clinical lead at once, so that the patient is followed by another way, and to the platform owner.

## ErasedAccountSessionsNotRevoked

**Meaning.** An account was erased and its sessions were not ended (`erased_account_sessions_not_revoked`): a token of that account may still work. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "erased_account_sessions_not_revoked"` ([Finding logs](#finding-logs)). The line holds `user_id`, `erased` (whether the account is gone), `step` and `error_type`.
2. Is Redis up? End the sessions of the user id of the line by hand once it is.

**Escalate** to the privacy owner.

## KafkaRetentionNotShortened

**Meaning.** A service could not give a Kafka topic the 7 days for which it may keep the events of users (`kafka_topic_retention_not_shortened`): the events of an erased account stay longer than we promise. Crisis events are not affected. Each service tries again, at the latest after 4 minutes. The mail stays `FIRING` for an hour after the last such line.

**First checks**

1. Find the line: `{service=~".+"} |= "kafka_topic_retention_not_shortened"` ([Finding logs](#finding-logs)). The line holds `topics` and `error_type`, and no user. Nothing leads from it to a person: it is about every erased account.
2. Repair the broker as in [A Kafka topic is missing](#a-kafka-topic-is-missing), "A topic that keeps its events for too long". No restart is needed.

**Escalate** to the platform owner, and to the privacy owner when it lasts for more than a day.

## ConsentClaimUnavailable

**Meaning.** The user service could not read the consent of more than 5 users in 10 minutes (`consent_claim_unavailable`): chat is closed for everybody who signs in or refreshes. The mail stays `FIRING` while the last 10 minutes hold more than 5 such lines; a second part, `failing="now"`, needs as many and ends 5 minutes after the last one. Up to 5 lines in 10 minutes send no mail: each is one person who has to sign in or refresh again.

**First checks**

1. Find the line: `{service=~".+"} |= "consent_claim_unavailable"` ([Finding logs](#finding-logs)). The line holds `user_id` and `error_type`, which says why.
2. Is the database up and migrated?

**Escalate** to the platform owner at once: people in need cannot chat.

## ErasureNotConfirmed

**Meaning.** A user has deleted their account more than 24 hours ago, and at least one service has not reported that it erased their data (`erasure_not_confirmed`). D-24 promises these 24 hours. User-service writes the line every 5 minutes for each such request, so the mail stays `FIRING` until it is confirmed, and for an hour after that.

**First checks**

1. Find the requests: `{service="user-service"} |= "erasure_not_confirmed"` ([Finding logs](#finding-logs)). The line holds `request_id`, the id of the erasure, and no user on purpose. Nothing leads from it to a person, and nobody has to be phoned.
2. Which service has not reported? With the login of an admin: `GET https://auth.<DOMAIN>/api/v1/admin/erasure-requests/<request_id>`. A service with `null` is one that has not. All open ones, on the host:

   ```bash
   docker compose exec -T postgres psql -U postgres -d solace -c "SELECT r.id, r.requested_at, ARRAY(SELECT unnest(r.expected_services) EXCEPT SELECT service_name FROM erasure_service_completions WHERE request_id = r.id) AS missing FROM erasure_requests r WHERE r.status = 'fanout' ORDER BY r.requested_at"
   ```
3. The log of that service since the time of the request: did it get `user.deleted`, and did a store fail? Is [DLQUnresolved](#dlqunresolved) firing for its group? Then repair the cause, and send the message again as step 4 there says.
4. After the second repeat, 23 hours after the deletion, user-service sends nothing more by itself. When the service has no dead letter to send again, give the request id and the name of the service to the engineering team: the data has to be erased there, and only the report of the service closes the request.

**Escalate** to the privacy owner the same day: the promised time is over.

## ErasureRepeatFailing

**Meaning.** User-service repeats every erasure 1 hour and 23 hours after the deletion, for what was stored about the user in between. It has failed at least 3 times within an hour (`erasure_repeat_failed` for one request, `erasure_repeat_pass_failed` for a whole pass). The first erasure is done, but newer rows about that user stay. It tries again every 5 minutes, and one or two failures send no mail.

**First checks**

1. Find the lines: `{service="user-service"} |~ "erasure_repeat_(failed|pass_failed)"` ([Finding logs](#finding-logs)). The line holds `error_type`, and for one request its `request_id`. It names no user, on purpose. Nothing leads from it to a person, and nobody has to be phoned.
2. The database and Kafka: [does it really run](#does-it-really-run)? The repeats go on by themselves when both are back.
3. The same request at every pass, while others work: the store that fails is in the log of user-service just before the line.

**Escalate** to the privacy owner if it lasts longer than a day: then [ErasureNotConfirmed](#erasurenotconfirmed) can follow.

## HostDiskUsage

**Meaning.** For 10 minutes a file system of the host has been more than 80% full. The mail names its mount point, as the host sees it. When the disk of the database is full, Postgres stops or refuses every new row, and no crisis can be recorded. The crises that the services find then wait in their memory only. Metrics: `node_filesystem_avail_bytes` and `node_filesystem_size_bytes`.

**A `RESOLVED` mail does not mean that there is space again.** While the disk is full, a `RESOLVED` mail of any alert is worth nothing, and so is an empty answer of Prometheus: it stores no new value then, and every alert ends by itself, this one too, at 100% ([What alerting cannot see](#what-alerting-cannot-see)). This alert also ends about 5 minutes after node-exporter stopped or could no longer measure the disk ([NodeExporterDown](#nodeexporterdown)). Look at `df -h`.

On the AWS host CloudWatch watches the data volume (`/var/lib/docker`) from outside, and mails at 80, 90 and 95 percent. Each of these alarms mails once.

**First checks**

1. On the host: `df -h`. **More than 98% full, or a service that cannot write? Go to [After a full disk](#after-a-full-disk) at once.** How much is left, and how fast does it go? Compare with `node_filesystem_avail_bytes` an hour ago.
2. `docker system df -v`: images, container logs or a volume? `docker image prune` frees images without a tag. Those of older releases have one: remove them as in the last step of [Upgrade](deploy.md#upgrade). Prometheus, Loki, the logs of the containers and the build cache have a cap, so what grows beside them is Postgres, its WAL or Kafka. Of Kafka look at the volume `kafka_data` too: its topics `solace.safety`, `solace.users` and `solace.audit` have no cap on their size, because a cap deletes events that nobody has read. The first two keep everything for 7 days. `solace.audit` has no limit of age either, and nothing is written to it. A topic from before this release has no cap either, only its 7 days. The largest ones, in MB: `docker compose exec kafka sh -c 'du -sm /var/lib/kafka/data/*-[0-9]* | sort -n | tail'`. One that grows fast has a sender in a loop: find it in the logs. If the disk fills meanwhile, make the volume larger.
3. The volume `pg_wal_spool` grows after a crash of the backup agent, and while its target is full: all WAL waits there until it is shipped. See [WalArchiveStale](#walarchivestale).
4. The disk of `BACKUP_TARGET_DIR`: old backups go by themselves after `BACKUP_RETENTION_DAYS`. Make the volume larger instead of deleting files by hand.

**Never** run `docker volume prune` or `docker compose down -v`, and never delete files of Postgres or in `pg_wal_spool`: that is the database, or the only copy of its last changes. **Never** delete files, events or topics of Kafka by hand either: `solace.safety` can hold a crisis that nobody was paged for yet, and `solace.users` an erasure that is not done.

**Escalate** to the platform owner, at once if less than 10% is left or the root disk will be full within a day.

### After a full disk

**Tell the on-call clinical lead first:** while the disk is full no crisis is stored, and nobody is paged. **Do not stop, restart or redeploy safety-service, orchestrator-service, therapy-service or diagnosis-service:** what they could not store is in their memory only.

A database or a broker that ended on the full disk does not come back when there is space again. Its restart needed the disk too, and Docker gave up. This makes room (the reserve is a file of 2 GB that is there to be deleted), stops autoheal, which could restart one of these four, and then starts what has certainly ended: first the stores, then the two services that page. It waits only for the stores: a page that goes out before user-service is ready goes to the fallback mailbox, and the clinicians are tried again. It leaves alone what runs, and also a service of which Docker does not say that it has ended: that one may still hold a crisis:

```bash
cd /opt/solace
rm -f /var/lib/docker/solace-reserve
df -h /var/lib/docker
docker compose stop autoheal
state() {
  ID=$(docker compose ps -a -q "$1") || { echo "no answer"; return; }
  [ -n "$ID" ] || { echo "no container"; return; }
  SAID=$(docker inspect --format '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}' $ID) && echo "$SAID" || echo "no answer"
}
FIRST="postgres redis zookeeper kafka user-service notification-service loki alloy"
for S in $(printf '%s\n' $FIRST $(docker compose config --services) | awk '!seen[$0]++'); do
  STATE=$(state "$S")
  case "$S $STATE" in
    *" no container") echo "$S has no container: create it as step 2 says"; continue ;;
    "migrate "* | *" running "*) continue ;;
    *" exited "* | *" dead "* | *" created "* | *" restarting "*) ;;
    *) echo "$S: Docker says '$STATE'. LEFT ALONE, it may still run"; continue ;;
  esac
  echo "$S does not run: starting it"
  docker compose restart "$S"
  case "$S" in postgres | redis | zookeeper | kafka) ;; *) continue ;; esac      # nobody waits for the others
  for TRY in $(seq 60); do
    case "$(state "$S")" in "running healthy" | "running ") break ;; esac
    sleep 5
  done
done
for S in $(docker compose config --services); do echo "$S $(state "$S")"; done
```

1. Is there no reserve, and `df` still shows no space? Remove the images of older releases ([Upgrade](deploy.md#upgrade), last step), or make the volume larger, and run the block again.
2. In the list at the end every service must say `running`, and `healthy` if it has a health check; `migrate` says `exited`. `running starting` needs a few minutes more: repeat the last line of the block. `no answer`, or `LEFT ALONE` above: Docker did not say whether the service runs. Do not restart it: wait a minute, and run the block again. **`no container`:** Docker did answer, and there is nothing to wait for. That service was never created, for example because the disk became full during a start, and it holds nothing. Set `SOLACE_IMAGE_TAG` to the tag of the release (`docker compose images` shows it) and create this one alone: `docker compose up -d --no-deps --no-build <service>`. Are several missing? Take them in the order of `FIRST` in the block, and wait until Postgres and Kafka say `running healthy` before you create a service. `migrate` comes right after Postgres, also when it says `created`: `docker inspect --format '{{.State.Status}} {{.State.ExitCode}}' $(docker compose ps -a -q migrate)` must say `exited 0` before you go on. Then run the block again. `paused`: `docker compose unpause <service>` lets it go on with what it holds. For any other one: `docker compose logs --tail 50 <service>`, repair it, and run the block again. Do not use `docker compose up -d` for one that has ended, only for `no container`: it believes that the dead one runs.
3. Did the block start one of the four services above? Then it had ended, and what it held is lost. For all four, whether they ran or not, do step 6 of [CrisisEventPublishFailures](#crisiseventpublishfailures) for the time since the disk was full. Prometheus knows nothing of that time, so read the containers:

   ```bash
   docker compose logs --since <UTC time at which the disk was full> safety-service orchestrator-service therapy-service diagnosis-service | grep -E "safety_crisis_record_failed|orchestrator_crisis_event_publish_failed|therapy_crisis_event_publish_failed|diagnosis_crisis_event_publish_failed|_lost|_abandoned|retry_full"
   ```

   Docker writes these lines to the same disk, so some can be missing: no line is no proof. Ask the clinical lead to look at the crisis alerts of that time. The lines of Loki: [LogPipelineDown](#logpipelinedown).
4. Find what filled the disk (steps 2 and 3 above), and repair that.
5. When `df -h /var/lib/docker` shows less than 80%, make the reserve again: `fallocate -l 2G /var/lib/docker/solace-reserve`.

## NodeExporterDown

**Meaning.** For 5 minutes Prometheus has not reached node-exporter, so nothing watches the disks, the age of the backups or the result of the nightly audit check. `WalArchiveStale` follows about 25 minutes after node-exporter stopped, and `BackupStale` after about 35 (earlier if the next base backup was due anyway), also when the backups are fine. Metric: `up{job="node"}`.

**First checks**

1. `docker compose ps node-exporter` and its log. After a full disk the list can be wrong: [does it really run](#does-it-really-run)?
2. `docker compose up -d node-exporter`, or `docker compose restart node-exporter` if it has ended and the list says that it runs. If it does not start, the error names the cause.
3. Until it is back, check by hand once a day: `df -h` and `docker compose run --rm --quiet-build backup status`.

**Escalate** to the platform owner if it is not back within an hour.

## BackupStale

**Meaning.** The last base backup of Postgres is older than 26 hours (one is due every 24 hours), or nothing has reported its age for 30 minutes. Until there is a new one, a restore takes longer and depends on more WAL files. Metric: `solace_backup_last_success_timestamp_seconds{store="postgres_base"}`, which the backup agent writes into a text file for node-exporter.

**In a development stack this alert and `WalArchiveStale` fire all the time**, because it has no backup agent, and that is correct: nothing is backed up there. Do not silence them in the rules. In staging and production they mean what they say.

**First checks**

1. Is [NodeExporterDown](#nodeexporterdown) firing? Then the age is unknown, and the backup may be fine. Work on that first.
2. `docker compose run --rm --quiet-build backup status`: the last successes, and the reason if something is wrong.
3. `docker compose ps pg-backup` and its log. After a full disk the list can be wrong: [does it really run](#does-it-really-run)? If the container does not exist, `docker-compose.backup.yml` is missing in `COMPOSE_FILE`. If it does not start, the volume of `BACKUP_TARGET_DIR` is probably not mounted.
4. Is the target full? See [HostDiskUsage](#hostdiskusage).
5. When the cause is gone: `docker compose run --rm --quiet-build backup backup-now`.

On the first start of a new environment the alert can fire until the first backup is finished.

**Escalate** to the platform owner the same day, and at once if `WalArchiveStale` fires too: changes are then not saved anywhere else. Do not start a risky change (migration, upgrade) before a backup has succeeded.

## WalArchiveStale

**Meaning.** For more than 20 minutes no WAL, the running record of every change, has reached the backup target, or nothing has reported that it did. If node-exporter stops, the last report grows old in the same way, and this alert fires about 25 minutes later although the WAL may be fine. If the database is lost now, more than the accepted 15 minutes of changes go with it (D-09). A quiet database does not raise it. Metric: `solace_backup_last_success_timestamp_seconds{store="postgres_wal"}`.

**First checks**

1. Is [NodeExporterDown](#nodeexporterdown) firing? Then the age is unknown: work on that first, and use `docker compose run --rm --quiet-build backup status` to see whether WAL still arrives. If not, go on as for [BackupStale](#backupstale), steps 2 to 4. In a development stack the alert always fires, as described there.
2. Is Postgres up and archiving? The log of `pg-backup` names an archive error.
3. Watch the disk: after a crash of the agent, or with a full target, all WAL waits in `pg_wal_spool`, and it is the only copy. Bring the agent back with `docker compose up -d pg-backup`; do not remove the volume.

**Escalate** to the platform owner at once if step 1 does not explain it within 15 minutes.

## PostgresCertificateExpires

**Meaning.** The certificate of Postgres or the CA that signed it ends within 30 days. Both are made together, for 365 days, and no render renews them. Every client checks them (D-15): from that day on no service, migration or backup can open a new connection to the database, no crisis is stored and nobody is paged. Metric: `solace_certificate_expiry_timestamp_seconds`, which the backup agent writes every hour.

**First checks**

1. Which one, and when: `docker compose exec -T pg-backup cat /textfile/solace_certificates.prom`. The number is in seconds since 1970; `date -u -d @<number>` shows it as a date. `server.crt` is the one that the running Postgres uses.
2. A `0` means that the agent could not read that certificate, not that it has ended: its log names the file. Is the file in `SOLACE_SECRETS_DIR` whole?
3. Choose a quiet hour within the next days and [renew the certificate](secrets.md#renew-the-postgres-certificate). The stack starts again for it, so tell the on-call clinical lead first.

**It is over** within about an hour and a half after the start, when the agent has written the new dates.

**Escalate** to the platform owner at once if less than 3 days are left.

## AuditWriteFailures

**Meaning.** Within about the last hour, the service in the mail could not write at least one row of the audit trail. What the user did was carried out, so the trail (D-10) now has a gap that nothing fills later. Metric: `solace_audit_write_failures_total`. The service name `unconfigured` means that a service writes no rows at all, because its audit trail was not set up at the start.

**First checks**

1. [Is it still happening](#is-it-still-happening)? Query `ALERTS{alertname="AuditWriteFailures",failing="now"}`: an empty answer means no failure in the last 5 minutes. Do step 3 in both cases.
2. Postgres and its log ([does it really run](#does-it-really-run)?): the rows go to the table `audit_events`.
3. The log of the service: `audit_write_failed` has the kind of event and of error. Note the times and the number of rows for the security owner.
4. `unconfigured`: search all service logs for `audit_unconfigured`, and check the last deploy.

**Escalate** to the security owner the same day, and at once if step 1 still names a service 10 minutes after the first mail, or for `unconfigured`: access to health data is then not recorded.

## AuditChainVerifyFailed

**Meaning.** One of two things, and the first step tells which. Either a check found the audit chain broken: a row was changed, is missing or was cut off the end. Or no check in user-service has confirmed the chain for 26 hours. User-service checks the whole chain at every start and then once a day. Metric: `solace_audit_chain_verify_ok` (1 good, 0 not, `NaN` unknown; the other services always export `NaN`).

**A `RESOLVED` mail does not mean that the trail is whole.** Rows that were cut off the end are reported once. After the next check, or a restart of user-service, the gauge says 1 again.

**First checks**

1. `docker compose logs --since 26h user-service`: look for `audit_chain_verify_failed` (broken; it has `reason` and `first_bad_seq`) and `audit_chain_verify_error` (the check could not run). Save the lines **before** you restart user-service: a restart forgets the last row that it had seen.
2. Check it now. A plain `exec` has no secrets, so the entrypoint must come first:

   ```bash
   docker compose exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify
   ```

   Exit code 0 and `"ok": true` mean that the rows that are there fit together. The last line on stderr has the reason and `tip_seq`.
3. `unknown_key`, or every row bad: was `AUDIT_HMAC_KEY` changed without keeping the old key as a retired one? See the [secrets runbook](secrets.md#rotate-the-audit-key).
4. If only a text file says 0 (`solace_audit_chain_verify_ok{job="node"}`), the nightly job found it or could not run: read the log of that job.

**Escalate** to the security owner at once if anything says broken. Treat it as tampering until it is explained. Change and delete nothing in `audit_events`, and keep the backups of the last days: they show what was there.

## AuditVerifyTextfileStale

**Meaning.** The nightly job on the host, which checks the audit chain and writes the result to `solace_audit.prom`, has written nothing for 26 hours. User-service still checks once a day, but only the nightly job knows the last row of the night before, and so notices rows that were cut off the end while user-service was restarted. The alert stays silent on a host where the job has never run, or where node-exporter could never read its file. Metric: `node_textfile_mtime_seconds`.

**A `RESOLVED` mail does not mean that the job runs again.** If the file was deleted or cannot be read any more, the alert ends 14 days after it was last seen, with nothing repaired, and then nobody watches the nightly check. Look at the file: `time() - node_textfile_mtime_seconds{file=~".*solace_audit[.]prom"}` must have an answer below 93600. If the job was removed on purpose, silence the alert for those 14 days.

**First checks**

1. The timer and the log of the job on the host. Exit code 2 means a wrong command line: nothing was checked and no file was written.
2. Is [NodeExporterDown](#nodeexporterdown) firing, or is `node_textfile_scrape_error` 1? Then the file may be fine and nobody can read it.
3. Run the check by hand: step 2 of [AuditChainVerifyFailed](#auditchainverifyfailed).

**Escalate** to the platform owner if the next night fails too, and to the security owner if the check by hand says broken.
