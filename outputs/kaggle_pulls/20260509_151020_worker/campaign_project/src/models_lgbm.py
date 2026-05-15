from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from .checkpoint import write_fold_checkpoint
from .validation import make_folds


def encode_categories(X: pd.DataFrame, X_test: pd.DataFrame, X_orig: Optional[pd.DataFrame], cat_cols: list[str]):
    frames = [X, X_test] + ([X_orig] if X_orig is not None else [])
    out = [f.copy() for f in frames]
    for col in cat_cols:
        values = pd.concat([f[col].astype("string") for f in out], ignore_index=True).astype("category")
        codes = values.cat.codes.astype("int32")
        start = 0
        for f in out:
            f[col] = codes.iloc[start:start + len(f)].to_numpy()
            start += len(f)
    return out[0], out[1], out[2] if X_orig is not None else None


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    X_orig: Optional[pd.DataFrame],
    y_orig: Optional[pd.Series],
    cat_cols: list[str],
    params: Dict[str, Any],
    seed: int,
    n_splits: int,
    use_gpu: bool = False,
    checkpoint_dir: Optional[str | os.PathLike[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, list[float]]:
    X, X_test, X_orig = encode_categories(X, X_test, X_orig, cat_cols)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    fold_scores = []
    base = {"objective": "binary", "n_jobs": max(1, min(6, (os.cpu_count() or 4) - 1)), "verbose": -1}
    base.update(params)
    if use_gpu:
        base["device_type"] = "gpu"
    for fold, (tr_idx, va_idx) in enumerate(make_folds(y, n_splits, seed), 1):
        X_tr = X.iloc[tr_idx].reset_index(drop=True)
        y_tr = y.iloc[tr_idx].reset_index(drop=True)
        if X_orig is not None and y_orig is not None:
            X_tr = pd.concat([X_tr, X_orig.reset_index(drop=True)], ignore_index=True)
            y_tr = pd.concat([y_tr, y_orig.reset_index(drop=True)], ignore_index=True)
        model = LGBMClassifier(**base, random_state=seed + fold * 101)
        model.fit(X_tr, y_tr, eval_set=[(X.iloc[va_idx], y.iloc[va_idx])], eval_metric="auc", categorical_feature=cat_cols)
        pred = model.predict_proba(X.iloc[va_idx])[:, 1]
        fold_test_pred = model.predict_proba(X_test)[:, 1]
        oof[va_idx] = pred
        test_pred += fold_test_pred / n_splits
        score = roc_auc_score(y.iloc[va_idx], pred)
        fold_scores.append(float(score))
        write_fold_checkpoint(
            checkpoint_dir,
            fold,
            va_idx,
            pred,
            fold_test_pred,
            oof,
            test_pred,
            fold_scores,
            {"model": "lightgbm", "fold": fold, "n_splits": n_splits},
        )
        print(f"lgbm fold {fold} AUC: {score:.6f}", flush=True)
    return oof, test_pred, float(roc_auc_score(y, oof)), fold_scores
