#!/usr/bin/env bash
set -euo pipefail

KERNEL_ID="${1:-}"
DEST="${2:-outputs/kaggle_pull_$(date +%Y%m%d_%H%M%S)}"
KAGGLE_BIN="${KAGGLE_BIN:-$(command -v kaggle || true)}"
if [ -z "${KAGGLE_BIN}" ] && [ -x ".venv/bin/kaggle" ]; then KAGGLE_BIN=".venv/bin/kaggle"; fi
if [ -z "${KAGGLE_BIN}" ]; then echo "Kaggle CLI not found"; exit 1; fi
if [ -z "${KERNEL_ID}" ]; then
  KERNEL_ID="$(python3 - <<'PY'
import json
print(json.load(open('kaggle_worker/kernel-metadata.json'))['id'])
PY
)"
fi
mkdir -p "${DEST}"
"${KAGGLE_BIN}" kernels output "${KERNEL_ID}" -p "${DEST}"
echo "Pulled outputs to ${DEST}"
