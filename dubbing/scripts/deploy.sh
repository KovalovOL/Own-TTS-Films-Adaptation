#!/bin/sh
# Build and (re)start everything on the server. Run there from anywhere: /opt/own-tts/dubbing/scripts/deploy.sh
# Only images whose inputs changed are rebuilt (BuildKit layer cache); unchanged containers keep running.
set -eu
cd "$(dirname "$0")/.."
C="docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.server.yml --profile workers"
$C build
$C up -d --remove-orphans
docker image prune -f --filter label=com.docker.compose.project=dubbing >/dev/null
$C ps --format '{{.Service}}\t{{.Status}}'
