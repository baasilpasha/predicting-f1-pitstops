#!/usr/bin/env bash
set -euo pipefail

ZIP_PATH="${1:-}"
DEST="${2:-outputs/unpacked_$(date +%Y%m%d_%H%M%S)}"
if [ -z "${ZIP_PATH}" ]; then
  echo "Usage: scripts/unpack_outputs.sh path/to/artifacts.zip [dest]"
  exit 1
fi
mkdir -p "${DEST}"
unzip -q "${ZIP_PATH}" -d "${DEST}"
echo "Unpacked ${ZIP_PATH} to ${DEST}"
