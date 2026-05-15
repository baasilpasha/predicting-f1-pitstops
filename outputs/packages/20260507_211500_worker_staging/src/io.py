from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .leakage import FORBIDDEN_COLUMNS, drop_forbidden_columns


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def unique_dir(base: str | Path, name: str) -> Path:
    root = Path(base)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{timestamp()}_{name}"
    suffix = 1
    while path.exists():
        path = root / f"{timestamp()}_{name}_{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def load_competition_data(cfg: Dict[str, Any], n_train: Optional[int] = None, n_test: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = cfg["paths"]
    train = pd.read_csv(paths["train_csv"], nrows=n_train)
    test = pd.read_csv(paths["test_csv"], nrows=n_test)
    sample = pd.read_csv(paths["sample_submission_csv"], nrows=n_test)
    return drop_forbidden_columns(train), drop_forbidden_columns(test), sample


def load_original_data(cfg: Dict[str, Any], n_rows: Optional[int] = None) -> Optional[pd.DataFrame]:
    path = Path(cfg.get("paths", {}).get("original_csv", ""))
    if not path.exists():
        return None
    original = pd.read_csv(path, nrows=n_rows)
    return drop_forbidden_columns(original)


def save_predictions(run_dir: Path, oof: np.ndarray, test_pred: np.ndarray, ids: pd.Series, target: str, prefix: str = "") -> Dict[str, str]:
    prefix = f"{prefix}_" if prefix else ""
    oof_path = run_dir / f"{prefix}oof.npy"
    test_path = run_dir / f"{prefix}test.npy"
    sub_path = run_dir / f"{prefix}submission.csv"
    np.save(oof_path, oof)
    np.save(test_path, test_pred)
    pd.DataFrame({"id": ids.values, target: np.clip(test_pred, 0, 1)}).to_csv(sub_path, index=False)
    return {"oof_path": str(oof_path), "test_path": str(test_path), "submission_path": str(sub_path)}


def zip_dir(source_dir: str | Path, zip_path: str | Path) -> Path:
    source_dir = Path(source_dir)
    zip_path = Path(zip_path)
    if zip_path.suffix == ".zip":
        base = zip_path.with_suffix("")
    else:
        base = zip_path
        zip_path = zip_path.with_suffix(".zip")
    if zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite {zip_path}")
    shutil.make_archive(str(base), "zip", source_dir)
    return zip_path
