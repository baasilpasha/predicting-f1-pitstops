from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np


def write_fold_checkpoint(
    checkpoint_dir: Optional[str | Path],
    fold: int,
    val_idx: np.ndarray,
    val_pred: np.ndarray,
    fold_test_pred: np.ndarray,
    partial_oof: np.ndarray,
    partial_test_pred: np.ndarray,
    fold_scores: list[float],
    extra: Optional[dict[str, Any]] = None,
) -> None:
    if checkpoint_dir is None:
        return
    root = Path(checkpoint_dir)
    folds_dir = root / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    np.save(folds_dir / f"fold_{fold:02d}_val_idx.npy", val_idx)
    np.save(folds_dir / f"fold_{fold:02d}_val_pred.npy", val_pred)
    np.save(folds_dir / f"fold_{fold:02d}_test_pred.npy", fold_test_pred)
    np.save(root / "partial_oof.npy", partial_oof)
    np.save(root / "partial_test.npy", partial_test_pred)

    payload: dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "completed_folds": len(fold_scores),
        "fold_scores": fold_scores,
    }
    if extra:
        payload.update(extra)
    (root / "partial_metrics.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
