#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$DIR/neutrino2" --serve --kv q4 --ctx 32768 --port 8080 "$@"
