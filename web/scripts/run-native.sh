#!/bin/sh
# Run one worker on this machine instead of in Docker (on a Mac: the only way to use the Apple GPU).
# Infra must be up: docker compose up -d postgres minio
#   scripts/run-native.sh separate|analyze|tts|enhance|media|localize|web
# Each service runs in its own environment under .runtime/ (they need different torch versions),
# at lowest CPU priority and with the 80% CPU / GPU-memory caps from dubcore.hardware.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
case "$1" in
  separate) ENV=enhance ;;          # torch 2.2: Demucs, DeepFilterNet, Bandit
  analyze|enhance) ENV=label ;;     # torch 2.11: Whisper, emotion2vec, ECAPA, Sidon
  tts) ENV=holos ;;                 # torch 2.11 + Holos, Python 3.14
  media|localize|web) ENV=app ;;    # no torch
  *) echo "usage: $0 separate|analyze|tts|enhance|media|localize|web" >&2; exit 2 ;;
esac
export DUB_DATABASE_URL="${DUB_DATABASE_URL:-postgresql://dub:dub@localhost:5432/dub}"
export DUB_S3_ENDPOINT="${DUB_S3_ENDPOINT:-localhost:9000}"
export DUB_FFMPEG="${DUB_FFMPEG:-$(command -v ffmpeg || echo "$ROOT/.venv/bin/ffmpeg")}"
export DUB_BANDIT_SRC="${DUB_BANDIT_SRC:-$ROOT/.runtime/src/bandit-v2}"
export DUB_CACHE_DIR="${DUB_CACHE_DIR:-$HOME/.cache/dub}"
export DUB_WORK_DIR="${DUB_WORK_DIR:-${TMPDIR:-/tmp}/dub-work}"
export DUB_ENV_FILE="${DUB_ENV_FILE:-$ROOT/.env}"
export PYTHONUNBUFFERED=1
exec nice -n 19 "$ROOT/.runtime/$ENV/bin/python" -m "dub_$1"
