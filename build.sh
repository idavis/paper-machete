#!/usr/bin/env bash
# Forward all arguments to build.py using the project virtualenv when present.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/.venv/bin/python"

if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || command -v python)"
fi

exec "$PY" "$ROOT/build.py" "$@"