#!/usr/bin/env bash
# Reproduce the 2026-11-15 Python Iris baseline experiment.
# Runs src/python/aucc_use.py and records the score in this directory.
# Usage (from anywhere): results/2026-11-15_python_iris_baseline/runall.sh
set -euo pipefail

# Resolve the repository root so every path below is relative to it.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

EXP_DIR="results/2026-11-15_python_iris_baseline"
PYTHON="src/python/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

SCORE="$("$PYTHON" src/python/aucc_use.py)"
echo "Iris KMeans AUCC: ${SCORE}" | tee "${EXP_DIR}/output.txt"

# Compare against the verified golden reference.
if diff -q "${EXP_DIR}/output.txt" "${EXP_DIR}/baseline_score.txt" >/dev/null; then
  echo "OK: matches baseline_score.txt"
else
  echo "MISMATCH: output.txt differs from baseline_score.txt" >&2
  exit 1
fi
