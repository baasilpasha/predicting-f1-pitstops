from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from .checkpoint import write_fold_checkpoint
from .validation import make_folds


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
    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    fold_scores = []
    base = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "thread_count": max(1, min(6, (os.cpu_count() or 4) - 1)),
        "verbose": 200,
        "allow_writing_files": False,
    }
    base.update(params)
    if use_gpu:
        base["task_type"] = "GPU"
    if "od_type" not in base and "early_stopping_rounds" not in base:
        base["od_type"] = "Iter"
        base["od_wait"] = 500
    for fold, (tr_idx, va_idx) in enumerate(make_folds(y, n_splits, seed), 1):
        X_tr = X.iloc[tr_idx].reset_index(drop=True)
        y_tr = y.iloc[tr_idx].reset_index(drop=True)
        if X_orig is not None and y_orig is not None:
            X_tr = pd.concat([X_tr, X_orig.reset_index(drop=True)], ignore_index=True)
            y_tr = pd.concat([y_tr, y_orig.reset_index(drop=True)], ignore_index=True)
        X_va = X.iloc[va_idx].reset_index(drop=True)
        y_va = y.iloc[va_idx].reset_index(drop=True)
        model = CatBoostClassifier(**base, random_seed=seed + fold * 101)
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_idx, use_best_model=True)
        pred = model.predict_proba(X_va)[:, 1]
        fold_test_pred = model.predict_proba(X_test)[:, 1]
        oof[va_idx] = pred
        test_pred += fold_test_pred / n_splits
        score = roc_auc_score(y_va, pred)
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
            {"model": "catboost", "fold": fold, "n_splits": n_splits},
        )
        print(f"catboost fold {fold} AUC: {score:.6f}", flush=True)
    return oof, test_pred, float(roc_auc_score(y, oof)), fold_scores
