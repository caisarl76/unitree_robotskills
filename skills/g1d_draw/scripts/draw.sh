#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$REPO_ROOT/skills/g1d_draw/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/skills/g1d_draw/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" -m skills.g1d_draw.src.main "$@"
