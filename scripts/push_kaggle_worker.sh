#!/usr/bin/env bash
set -euo pipefail

python3 campaign.py package-kaggle
KAGGLE_BIN="${KAGGLE_BIN:-$(command -v kaggle || true)}"
if [ -z "${KAGGLE_BIN}" ] && [ -x ".venv/bin/kaggle" ]; then KAGGLE_BIN=".venv/bin/kaggle"; fi
if [ -z "${KAGGLE_BIN}" ]; then echo "Kaggle CLI not found"; exit 1; fi
if [[ "${KAGGLE_BIN}" != /* ]]; then KAGGLE_BIN="../${KAGGLE_BIN}"; fi
cd kaggle_worker
"${KAGGLE_BIN}" kernels push -p .
