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


def _competition_paths(paths: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    configured = (
        Path(paths["train_csv"]),
        Path(paths["test_csv"]),
        Path(paths["sample_submission_csv"]),
    )
    if all(path.exists() for path in configured):
        return configured

    bases = [
        Path(paths.get("data_dir", "")),
        Path("/kaggle/input/competitions/playground-series-s6e5"),
        Path("/kaggle/input/playground-series-s6e5"),
    ]
    for base in bases:
        train = base / "train.csv"
        test = base / "test.csv"
        sample = base / "sample_submission.csv"
        if train.exists() and test.exists() and sample.exists():
            return train, test, sample

    input_root = Path("/kaggle/input")
    if input_root.exists():
        for train in input_root.rglob("train.csv"):
            base = train.parent
            test = base / "test.csv"
            sample = base / "sample_submission.csv"
            if test.exists() and sample.exists():
                return train, test, sample
    return configured


def _original_path(path: Path) -> Path:
    if path.exists():
        return path
    candidates = [
        Path("/kaggle/input/f1-strategy-dataset-pit-stop-prediction/f1_strategy_dataset_v4.csv"),
        Path("/kaggle/input/datasets/aadigupta1601/f1-strategy-dataset-pit-stop-prediction/f1_strategy_dataset_v4.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    input_root = Path("/kaggle/input")
    if input_root.exists():
        matches = list(input_root.rglob("f1_strategy_dataset_v4.csv"))
        if matches:
            return matches[0]
    return path


def load_competition_data(cfg: Dict[str, Any], n_train: Optional[int] = None, n_test: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = cfg["paths"]
    train_path, test_path, sample_path = _competition_paths(paths)
    train = pd.read_csv(train_path, nrows=n_train)
    test = pd.read_csv(test_path, nrows=n_test)
    sample = pd.read_csv(sample_path, nrows=n_test)
    return drop_forbidden_columns(train), drop_forbidden_columns(test), sample


def load_original_data(cfg: Dict[str, Any], n_rows: Optional[int] = None) -> Optional[pd.DataFrame]:
    path = _original_path(Path(cfg.get("paths", {}).get("original_csv", "")))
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
