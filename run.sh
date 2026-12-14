#!/usr/bin/env bash
# Launcher used by scripts/guarded.sh: project venv python.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
exec "$ROOT/.venv/bin/python" "$@"
