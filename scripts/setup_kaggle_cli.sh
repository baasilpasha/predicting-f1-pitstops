#!/usr/bin/env bash
set -euo pipefail

echo "Checking Kaggle CLI..."
KAGGLE_BIN="${KAGGLE_BIN:-}"
if [ -z "${KAGGLE_BIN}" ]; then
  if command -v kaggle >/dev/null 2>&1; then
    KAGGLE_BIN="$(command -v kaggle)"
  elif [ -x ".venv/bin/kaggle" ]; then
    KAGGLE_BIN=".venv/bin/kaggle"
  fi
fi
if [ -z "${KAGGLE_BIN}" ]; then
  echo "Kaggle CLI not found. Install with: python3 -m pip install --user kaggle"
  exit 1
fi

if [ ! -f "${HOME}/.kaggle/kaggle.json" ]; then
  echo "Missing ${HOME}/.kaggle/kaggle.json"
  echo "Create a Kaggle API token, place it there, then run: chmod 600 ~/.kaggle/kaggle.json"
  exit 1
fi

chmod 600 "${HOME}/.kaggle/kaggle.json"
"${KAGGLE_BIN}" config view
echo "Kaggle CLI ready."
