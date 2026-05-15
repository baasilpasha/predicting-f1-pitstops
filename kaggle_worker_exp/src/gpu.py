from __future__ import annotations

import os
import subprocess
from typing import Any, Dict


def gpu_report() -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES", ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "nvidia_smi_ok": False,
        "torch_cuda_available": None,
        "gpu_available": False,
        "messages": [],
    }
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            check=True,
            text=True,
            capture_output=True,
            timeout=15,
        )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        report["nvidia_smi_ok"] = bool(lines)
        report["nvidia_smi"] = lines
    except Exception as exc:
        report["messages"].append(f"nvidia-smi unavailable: {exc}")

    try:
        import torch

        report["torch_cuda_available"] = bool(torch.cuda.is_available())
        report["torch_cuda_device_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            report["torch_cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        report["messages"].append(f"torch cuda probe unavailable: {exc}")

    visible = report["nvidia_visible_devices"]
    hidden_by_env = visible in {"", "none", "void", "NoDevFiles"}
    report["gpu_available"] = bool(report["nvidia_smi_ok"] or report["torch_cuda_available"]) and not hidden_by_env
    return report


def require_or_fallback_gpu(cfg: Dict[str, Any]) -> bool:
    training = cfg.get("training", {})
    requested = bool(training.get("use_gpu", False))
    if not requested:
        return False

    report = gpu_report()
    if report["gpu_available"]:
        print("GPU probe passed:", report, flush=True)
        return True

    message = f"GPU requested but unavailable. Probe: {report}"
    if training.get("require_gpu", False):
        raise RuntimeError(message)

    print("WARNING:", message, flush=True)
    print("WARNING: Falling back to CPU-safe model settings for this run.", flush=True)
    return False
