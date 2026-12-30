#!/bin/sh
# Starts Loki, and keeps its volume below LOKI_KEEP_MB (WS-03.F11; docker-compose.observability.yml, service loki).
#
# Loki deletes lines by their age only (retention_period of loki-config.yml, 31 days). Its volume is on the disk of the
# database, and a full disk stops Postgres, so a loud month must not fill it. Every 10 minutes this looks at the files, and
# writes the number of days that fits into a file that Loki reads again by itself. The oldest lines go then. A new line is
# never refused: an alert may need it. Loki keeps at least 24 hours, and deletes a file two hours after it was due.
# tests/deploy/test_ws03_f11_loki_size.py
set -u

DATA=${LOKI_DATA:-/loki}
LIMITS=${LOKI_LIMITS:-/tmp/limits.yml}
MOST=31     # the retention_period of loki-config.yml, in days
: "${LOKI_KEEP_MB:?}"

# How many whole days fit. A file of lines was last written at the end of its lines. Everything else (what Loki has not
# handed over yet, its positions) counts too, but does not go by age. In blocks, because many files are smaller than one.
days() {
  find "$DATA" -type f -exec stat -c '%Y %b %n' {} + 2>/dev/null |
    awk -v now="$(date +%s)" -v keep="$LOKI_KEEP_MB" -v most="$MOST" '
      $3 ~ /\/chunks\// { day = int((now - $1) / 86400); size[day < 0 ? 0 : day >= most ? most - 1 : day] += $2; next }
      { used += $2 }
      END { for (day = 0; day < most; day++) { used += size[day]; if (used > keep * 2048) break }
            print day < 1 ? 1 : day }'
}

limits() {
  fit=$(days)
  case $fit in '' | *[!0-9]*) return ;; esac      # nobody knows: Loki goes on with what it has
  printf 'overrides:\n  fake:\n    retention_period: %dh\n' "$((fit * 24))" >"$LIMITS.new" && mv "$LIMITS.new" "$LIMITS"
  [ "$fit" = "$said" ] || echo "keep-size: of the 31 days, $fit days fit into $LOKI_KEEP_MB MB, and Loki keeps these"
  said=$fit
}

said=$MOST
limits
while sleep "${LOKI_LOOK_EVERY:-600}"; do limits; done &
exec loki -runtime-config.file="$LIMITS" "$@"
