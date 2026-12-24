#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$DIR/neutrino2" --cli --kv q8 --ctx 16384 "$@"
