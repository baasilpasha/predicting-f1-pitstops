import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from train_sequence_ensemble import ID_COL, OUT_DIR, SEED, TARGET, prepare_data


N_SPLITS = 3
CPU_THREADS = max(1, min(6, (os.cpu_count() or 4) - 1))


def run_cv(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    cat_cols: list[str],
    params: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    feature_cols = list(X.columns)
    cat_idx = [feature_cols.index(c) for c in cat_cols]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    test_pool = Pool(X_test, cat_features=cat_idx)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        train_pool = Pool(X.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat_idx)
        valid_pool = Pool(X.iloc[va_idx], y.iloc[va_idx], cat_features=cat_idx)
        model = CatBoostClassifier(**params, random_seed=SEED + 97 * fold)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        pred = model.predict_proba(valid_pool)[:, 1]
        oof[va_idx] = pred
        test_pred += model.predict_proba(test_pool)[:, 1] / N_SPLITS
        print(f"{name} fold {fold} AUC: {roc_auc_score(y.iloc[va_idx], pred):.6f}", flush=True)

    auc = roc_auc_score(y, oof)
    print(f"{name} OOF AUC: {auc:.6f}", flush=True)
    return oof, test_pred, auc


def main() -> None:
    print(f"Using CPU threads: {CPU_THREADS}", flush=True)
    X, y, X_test, cat_cols, test_id = prepare_data()
    print(f"Train shape: {X.shape}; test shape: {X_test.shape}; cat cols: {cat_cols}", flush=True)

    configs = {
        "cat_depth8_lr035": {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "iterations": 2600,
            "learning_rate": 0.035,
            "depth": 8,
            "l2_leaf_reg": 8.0,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.88,
            "random_strength": 0.8,
            "od_type": "Iter",
            "od_wait": 180,
            "thread_count": CPU_THREADS,
            "verbose": 250,
            "allow_writing_files": False,
        },
        "cat_depth9_lr028": {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "iterations": 3200,
            "learning_rate": 0.028,
            "depth": 9,
            "l2_leaf_reg": 10.0,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.84,
            "random_strength": 1.0,
            "od_type": "Iter",
            "od_wait": 220,
            "thread_count": CPU_THREADS,
            "verbose": 250,
            "allow_writing_files": False,
        },
    }

    oofs = {}
    tests = {}
    scores = {}
    for name, params in configs.items():
        oof, pred, auc = run_cv(name, X, y, X_test, cat_cols, params)
        oofs[name] = oof
        tests[name] = pred
        scores[name] = auc
        np.save(OUT_DIR / f"oof_{name}.npy", oof)
        np.save(OUT_DIR / f"test_{name}.npy", pred)

    best_name = max(scores, key=scores.get)
    sub_path = OUT_DIR / "submission_catboost_cv_optimized.csv"
    pd.DataFrame({ID_COL: test_id, TARGET: tests[best_name].clip(0, 1)}).to_csv(sub_path, index=False)

    metrics = {
        "scores": {k: float(v) for k, v in scores.items()},
        "best_model": best_name,
        "best_auc": float(scores[best_name]),
        "submission_file": str(sub_path),
    }
    with open(OUT_DIR / "metrics_catboost_cv_optimized.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
