from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional


TERMINAL_SUCCESS = {"complete", "completed", "success", "succeeded"}
TERMINAL_FAILURE = {"error", "failed", "cancelled", "canceled"}


def kaggle_bin(cfg: Dict[str, Any]) -> str:
    configured = cfg.get("automation", {}).get("kaggle_bin")
    if configured and Path(configured).exists():
        return str(configured)
    for candidate in ["kaggle", ".venv/bin/kaggle"]:
        if candidate == "kaggle":
            try:
                subprocess.run([candidate, "--version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return candidate
            except Exception:
                continue
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError("Kaggle CLI not found. Set automation.kaggle_bin or install kaggle.")


def run_kaggle(cfg: Dict[str, Any], args: list[str], cwd: Optional[Path] = None, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [kaggle_bin(cfg)] + args
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check, text=True, capture_output=True)


def kernel_id(cfg: Dict[str, Any]) -> str:
    return cfg.get("kaggle", {}).get("id") or "baasilatron/f1-pitstop-campaign-worker"


def push_kernel(cfg: Dict[str, Any], worker_dir: Path = Path("kaggle_worker")) -> str:
    result = run_kaggle(cfg, ["kernels", "push", "-p", str(worker_dir)])
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return kernel_id(cfg)


def status_kernel(cfg: Dict[str, Any], kid: Optional[str] = None) -> str:
    kid = kid or kernel_id(cfg)
    result = run_kaggle(cfg, ["kernels", "status", kid], check=False)
    text = (result.stdout + "\n" + result.stderr).strip()
    print(text, flush=True)
    lowered = text.lower()
    for status in TERMINAL_SUCCESS | TERMINAL_FAILURE | {"running", "queued"}:
        if status in lowered:
            return status
    return lowered.splitlines()[-1] if lowered else "unknown"


def wait_for_kernel(cfg: Dict[str, Any], kid: Optional[str] = None, poll_seconds: int = 300) -> str:
    while True:
        status = status_kernel(cfg, kid)
        if status in TERMINAL_SUCCESS or status in TERMINAL_FAILURE:
            return status
        time.sleep(poll_seconds)


def pull_kernel_outputs(cfg: Dict[str, Any], dest: Path, kid: Optional[str] = None) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    result = run_kaggle(cfg, ["kernels", "output", kid or kernel_id(cfg), "-p", str(dest)])
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return dest
