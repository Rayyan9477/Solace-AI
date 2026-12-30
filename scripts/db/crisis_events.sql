-- After a restore, and before any service starts: which crisis events nobody has dealt with (WS-03.F7).
--
--     docker compose exec -T postgres psql -U postgres -d solace < scripts/db/crisis_events.sql
--
-- It only reads, and shows ids, times and codes, never a text. See "Before the services start again" in
-- docs/runbooks/backup-restore.md. The clinical lead decides about every row. The two event types are those that page a clinician
-- (CRISIS_PAGE_EVENT_TYPES of solace_events.retention). A dead letter counts only when it is one of notification-service or of an
-- outbox, as in crisis_lookup: analytics-service reads the same events in a group of its own, and pages nobody.

-- 1. Events that go out at the first start, of every service.
SELECT 'waits for the start' AS crisis_event, source_service AS service, event_type, event_id, aggregate_id AS user_id, created_at
FROM event_outbox
WHERE event_type IN ('safety.crisis.detected', 'safety.escalation.triggered') AND status IN ('PENDING', 'PUBLISHING')
UNION ALL
SELECT CASE WHEN is_retriable THEN 'failed, waits for the start' ELSE 'failed for good, nobody was paged' END,
       consumer_group, event_type, event_id, user_id, dlq_entry_at
FROM event_dead_letter
WHERE NOT resolved AND (consumer_group = 'solace-group-notifications' OR consumer_group LIKE 'outbox:%')
                   AND (event_type IN ('safety.crisis.detected', 'safety.escalation.triggered')
                        OR (event_type IS NULL AND original_topic = 'solace.safety'))
ORDER BY created_at;

-- 2. Events that went to Kafka, or could not be sent, and that notification-service never dealt with. Nothing sends them again. On
-- a host that still has its Kafka volume some of them may be read there after the start.
SELECT CASE status WHEN 'FAILED' THEN 'could not be sent' ELSE 'sent, and nobody handled it' END AS crisis_event,
       source_service AS service, event_type, event_id, aggregate_id AS user_id, created_at
FROM event_outbox AS e
WHERE event_type IN ('safety.crisis.detected', 'safety.escalation.triggered') AND status IN ('PUBLISHED', 'FAILED')
  AND NOT EXISTS (SELECT 1 FROM processed_events AS p
                  WHERE p.event_id = e.event_id AND p.consumer_group = 'solace-group-notifications')
  AND NOT EXISTS (SELECT 1 FROM crisis_alerts AS a WHERE a.user_id = e.aggregate_id
                  AND a.correlation_ids @> ARRAY[(e.event_payload->'metadata'->>'correlation_id')::uuid])
  AND NOT EXISTS (SELECT 1 FROM event_dead_letter AS d WHERE d.event_id = e.event_id AND NOT d.resolved
                  AND d.consumer_group IN ('solace-group-notifications', 'outbox:' || e.source_service))
ORDER BY created_at;

-- 3. Alerts that are open, which notification-service sends again in its first minute.
SELECT alert_id, user_id, max_level, opened_at, last_paged_at, repage_count FROM crisis_alerts WHERE status = 'open' ORDER BY opened_at;
