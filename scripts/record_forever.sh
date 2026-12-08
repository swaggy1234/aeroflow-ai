#!/bin/bash
# Record live OpenSky traffic around Logan for days.
#   - keeps the Mac awake (caffeinate -i) while this script runs
#   - restarts the live server 10 s after any crash or exit
#   - every server run writes a new data/recordings/bos_YYYYMMDD_HHMMSS.jsonl
#   - logs go to data/logs/recorder_YYYYMMDD_HHMMSS.log
# Stop with Ctrl+C in this terminal (or: pkill -f record_forever.sh).
set -u
cd "$(dirname "$0")/.." || exit 1
PY="$HOME/anaconda3/bin/python"
PORT="${PORT:-$(grep -E '^PORT=' .env 2>/dev/null | cut -d= -f2)}"
PORT="${PORT:-8765}"
mkdir -p data/logs data/recordings
LOG="data/logs/recorder_$(date +%Y%m%d_%H%M%S).log"

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already in use (another AeroFlow server?). Stop it first:"
  echo "  pkill -f aeroflow.live.server"
  exit 1
fi

caffeinate -i -w $$ &          # no idle sleep until this script exits
CHILD=""
stop() {
  echo "$(date '+%F %T') recorder stopped by user" | tee -a "$LOG"
  [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null
  exit 0
}
trap stop INT TERM

echo "Recording to data/recordings/, log: $LOG  (Ctrl+C to stop)"
while true; do
  echo "$(date '+%F %T') starting live server" >> "$LOG"
  "$PY" -u -m aeroflow.live.server >> "$LOG" 2>&1 &
  CHILD=$!
  wait "$CHILD"
  RC=$?
  echo "$(date '+%F %T') server exited with code $RC; restarting in 10 s" >> "$LOG"
  CHILD=""
  sleep 10 &
  wait $!                      # interruptible, so Ctrl+C stops at once
done
