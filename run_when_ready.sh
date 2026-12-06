#!/usr/bin/env bash
# Start a harness run once Codex usage is available again.
#
#   bash run_when_ready.sh "YYYY-MM-DD HH:MM" topics/<question>.txt runs/<log name>.log [rounds]
#
# Waits until the given local time, then checks Codex with a one-line request every 15 minutes (up to 8
# tries) and starts the run as soon as Codex answers. Everything is appended to the log file.
set -u
START="$1"; TOPIC="$2"; LOG="$3"; ROUNDS="${4:-3}"
cd "$(dirname "$0")"
target=$(date -d "$START" +%s)
echo "[$(date '+%F %T')] waiting until $START to start: $TOPIC (rounds $ROUNDS)" >> "$LOG"
while [ "$(date +%s)" -lt "$target" ]; do sleep 60; done

for try in 1 2 3 4 5 6 7 8; do
  reply=$(timeout 300 node -e "
import('./lib/clis.mjs').then(async m => {
  const ask = m.liveClient({ codex: m.locate('codex') }, { timeout: 240000 });
  try { console.log((await ask('codex', { prompt: 'Reply with exactly: OK', web: false })).trim()); }
  catch (e) { console.log('ERROR ' + e.message.slice(0, 300)); }
});" 2>&1 | tail -n 1)
  echo "[$(date '+%F %T')] codex check $try: $reply" >> "$LOG"
  if [ "$reply" = "OK" ]; then
    echo "[$(date '+%F %T')] starting harness" >> "$LOG"
    node harness.mjs run "$(cat "$TOPIC")" --agents claude,codex --rounds "$ROUNDS" --timeout 900 >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] harness exit $rc" >> "$LOG"
    exit $rc
  fi
  sleep 900
done
echo "[$(date '+%F %T')] gave up: codex still unavailable" >> "$LOG"
exit 2
