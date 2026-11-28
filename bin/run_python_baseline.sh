#!/usr/bin/env bash
# Run the Python reference AUCC implementation (golden baseline) on Iris.
# Usage (from anywhere): bin/run_python_baseline.sh
set -euo pipefail

# Resolve the repository root so every path below is relative to it.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="src/python/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

"$PYTHON" src/python/aucc_use.py
