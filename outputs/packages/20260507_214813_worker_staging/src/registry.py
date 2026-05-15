from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd


EXPERIMENT_COLUMNS = ["time", "name", "model", "feature_set", "auc", "oof_path", "test_path", "submission_path", "run_dir", "notes"]
BLEND_COLUMNS = ["time", "name", "auc", "weights", "oof_path", "test_path", "submission_path", "run_dir", "notes"]
SUBMISSION_COLUMNS = ["time", "name", "source", "auc", "submission_path", "confirmed", "notes"]


def ensure_registries(registry_dir: str | Path) -> None:
    registry_dir = Path(registry_dir)
    registry_dir.mkdir(parents=True, exist_ok=True)
    for filename, columns in [
        ("experiments.csv", EXPERIMENT_COLUMNS),
        ("blends.csv", BLEND_COLUMNS),
        ("submissions.csv", SUBMISSION_COLUMNS),
    ]:
        path = registry_dir / filename
        if not path.exists():
            pd.DataFrame(columns=columns).to_csv(path, index=False)


def append_row(path: str | Path, row: Dict[str, Any], columns: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=columns)
    df = pd.concat([df, pd.DataFrame([{c: row.get(c, "") for c in columns}])], ignore_index=True)
    df.to_csv(path, index=False)


def register_experiment(registry_dir: str | Path, row: Dict[str, Any]) -> None:
    append_row(Path(registry_dir) / "experiments.csv", row, EXPERIMENT_COLUMNS)


def register_blend(registry_dir: str | Path, row: Dict[str, Any]) -> None:
    append_row(Path(registry_dir) / "blends.csv", row, BLEND_COLUMNS)


def register_submission(registry_dir: str | Path, row: Dict[str, Any]) -> None:
    append_row(Path(registry_dir) / "submissions.csv", row, SUBMISSION_COLUMNS)
