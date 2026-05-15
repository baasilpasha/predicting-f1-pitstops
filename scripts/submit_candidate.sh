#!/usr/bin/env bash
set -euo pipefail

SUBMISSION="${1:-}"
MESSAGE="${2:-F1 pit stop campaign candidate}"
CONFIRM="${3:-}"
KAGGLE_BIN="${KAGGLE_BIN:-$(command -v kaggle || true)}"
if [ -z "${KAGGLE_BIN}" ] && [ -x ".venv/bin/kaggle" ]; then KAGGLE_BIN=".venv/bin/kaggle"; fi
if [ -z "${KAGGLE_BIN}" ]; then echo "Kaggle CLI not found"; exit 1; fi
if [ -z "${SUBMISSION}" ]; then
  echo "Usage: scripts/submit_candidate.sh submission.csv 'message' YES_SUBMIT"
  exit 1
fi
if [ "${CONFIRM}" != "YES_SUBMIT" ]; then
  echo "Refusing to submit. Re-run with third arg YES_SUBMIT after human review."
  exit 1
fi
python3 campaign.py register-submission --name "$(basename "${SUBMISSION}")" --source "${SUBMISSION}" --confirm YES_SUBMIT
"${KAGGLE_BIN}" competitions submit -c playground-series-s6e5 -f "${SUBMISSION}" -m "${MESSAGE}"
