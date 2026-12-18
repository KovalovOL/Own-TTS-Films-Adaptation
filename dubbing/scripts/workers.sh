#!/bin/sh
# Keep the native (Apple GPU) workers running in the background. Idle they hold ~150-200 MB each and use no CPU:
# models are loaded only for a step and freed after it (DUB_KEEP_MODELS=0); one heavy step runs at a time.
#   scripts/workers.sh start|stop|restart|status   [services...]   (default: separate analyze tts enhance)
# Logs: .runtime/workers/<service>.log, and on the monitor page.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="$ROOT/.runtime/workers"; mkdir -p "$DIR"
cmd="${1:-status}"; [ $# -gt 0 ] && shift
SERVICES="${*:-separate analyze tts enhance}"

alive() { [ -f "$DIR/$1.pid" ] && kill -0 "$(cat "$DIR/$1.pid")" 2>/dev/null; }

start() {
  if alive "$1"; then echo "$1: already running (pid $(cat "$DIR/$1.pid"))"; return; fi
  nohup "$ROOT/dubbing/scripts/run-native.sh" "$1" >> "$DIR/$1.log" 2>&1 &
  echo $! > "$DIR/$1.pid"; echo "$1: started (pid $!)"
}

stop() {
  if alive "$1"; then
    pid=$(cat "$DIR/$1.pid"); kill "$pid"
    i=0; while kill -0 "$pid" 2>/dev/null && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done  # finishes the current step's cleanup
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
    echo "$1: stopped"
  else echo "$1: not running"; fi
  rm -f "$DIR/$1.pid"
}

for s in $SERVICES; do
  case "$cmd" in
    start) start "$s" ;;
    stop) stop "$s" ;;
    restart) stop "$s"; start "$s" ;;
    status) if alive "$s"; then ps -o rss=,%cpu= -p "$(cat "$DIR/$s.pid")" | awk -v s="$s" '{printf "%-9s running  %5.0f MB  %s%% CPU\n", s, $1/1024, $2}'
            else printf "%-9s stopped\n" "$s"; fi ;;
    *) echo "usage: $0 start|stop|restart|status [services...]" >&2; exit 2 ;;
  esac
done
