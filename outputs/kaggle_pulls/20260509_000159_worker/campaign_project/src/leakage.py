from __future__ import annotations

from typing import Iterable, List

import pandas as pd


FORBIDDEN_COLUMNS = {"Normalized_TyreLife"}


def drop_forbidden_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in FORBIDDEN_COLUMNS if c in df.columns], errors="ignore")


def find_forbidden_columns(frames: Iterable[pd.DataFrame]) -> List[str]:
    found = set()
    for frame in frames:
        found.update(FORBIDDEN_COLUMNS.intersection(frame.columns))
    return sorted(found)


def assert_no_leakage(*frames: pd.DataFrame) -> None:
    found = find_forbidden_columns(frames)
    if found:
        raise ValueError(f"Leakage audit failed. Forbidden columns present: {found}")


def audit_schema(train: pd.DataFrame, test: pd.DataFrame, target: str, id_col: str) -> dict:
    assert_no_leakage(train, test)
    issues = []
    if target not in train.columns:
        issues.append(f"target missing from train: {target}")
    if target in test.columns:
        issues.append(f"target present in test: {target}")
    if id_col not in train.columns or id_col not in test.columns:
        issues.append(f"id column missing: {id_col}")
    if train[id_col].duplicated().any():
        issues.append("duplicate train ids")
    if test[id_col].duplicated().any():
        issues.append("duplicate test ids")
    return {"ok": not issues, "issues": issues, "train_rows": len(train), "test_rows": len(test)}
