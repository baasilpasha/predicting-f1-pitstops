#!/usr/bin/env bash
set -euo pipefail

KAGGLE_BIN="${KAGGLE_BIN:-.venv/bin/kaggle}"
KERNEL_ID="${KERNEL_ID:-baasilatron/f1-pit-stop-campaign-worker}"
WORKER_DIR="${WORKER_DIR:-kaggle_worker}"
POLL_SECONDS="${POLL_SECONDS:-1800}"
TARGET_AUC="${TARGET_AUC:-0.96}"
PULL_ROOT="${PULL_ROOT:-outputs/kaggle_pulls}"

best_auc() {
  python3 - <<'PY'
import pandas as pd
from pathlib import Path

best = -1.0
for path in [Path("outputs/registry/experiments.csv"), Path("outputs/registry/blends.csv")]:
    if path.exists():
        df = pd.read_csv(path)
        if "auc" in df:
            vals = pd.to_numeric(df["auc"], errors="coerce").dropna()
            if len(vals):
                best = max(best, float(vals.max()))
print(f"{best:.12f}")
PY
}

pull_and_ingest() {
  local stamp pull_dir artifact
  stamp="$(date -u +%Y%m%d_%H%M%S)"
  pull_dir="${PULL_ROOT}/${stamp}_worker"
  mkdir -p "${pull_dir}"
  "${KAGGLE_BIN}" kernels output "${KERNEL_ID}" -p "${pull_dir}"
  artifact="${pull_dir}/artifacts.zip"
  if [[ -f "${artifact}" ]]; then
    python3 campaign.py ingest --artifact "${artifact}"
  else
    echo "WARNING: ${artifact} not found; skipping ingest."
  fi
  python3 campaign.py blend
  python3 campaign.py stack
  python3 campaign.py report
}

push_next() {
  python3 campaign.py package-kaggle --worker-dir "${WORKER_DIR}"
  "${KAGGLE_BIN}" kernels push -p "${WORKER_DIR}"
}

while true; do
  echo "[$(date)] checking ${KERNEL_ID}"
  status_output="$("${KAGGLE_BIN}" kernels status "${KERNEL_ID}" 2>&1 || true)"
  echo "${status_output}"

  if echo "${status_output}" | grep -q 'KernelWorkerStatus.RUNNING\|KernelWorkerStatus.QUEUED'; then
    echo "Worker still active; sleeping ${POLL_SECONDS}s."
    sleep "${POLL_SECONDS}"
    continue
  fi

  if echo "${status_output}" | grep -q 'KernelWorkerStatus.COMPLETE'; then
    echo "Worker complete; pulling, ingesting, blending, stacking, and reporting."
    pull_and_ingest
    current_best="$(best_auc)"
    echo "Current best local OOF AUC: ${current_best}"
    target_reached="$(python3 - <<PY
best = float("${current_best}")
target = float("${TARGET_AUC}")
print("yes" if best >= target else "no")
PY
)"
    if [[ "${target_reached}" == "yes" ]]; then
      echo "Target reached: ${current_best} >= ${TARGET_AUC}. Not pushing another worker."
      exit 0
    fi
    echo "Target not reached; pushing next worker."
    push_next
    sleep "${POLL_SECONDS}"
    continue
  fi

  if echo "${status_output}" | grep -q 'KernelWorkerStatus.ERROR\|KernelWorkerStatus.FAILED\|KernelWorkerStatus.CANCEL'; then
    echo "Worker ended unsuccessfully; pulling available logs/outputs, then stopping for inspection."
    pull_and_ingest || true
    exit 1
  fi

  echo "Unknown status; sleeping ${POLL_SECONDS}s."
  sleep "${POLL_SECONDS}"
done
