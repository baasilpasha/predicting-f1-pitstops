import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, log_evaluation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from train_sequence_ensemble import ID_COL, OUT_DIR, SEED, TARGET, prepare_data


N_SPLITS = 3
CPU_THREADS = max(1, min(4, (os.cpu_count() or 4) - 1))


def encode_categories(
    X: pd.DataFrame, X_test: pd.DataFrame, cat_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    X = X.copy()
    X_test = X_test.copy()
    combined = pd.concat([X[cat_cols], X_test[cat_cols]], axis=0, ignore_index=True)
    for col in cat_cols:
        codes = combined[col].astype("category").cat.codes.astype("int16")
        X[col] = codes.iloc[: len(X)].to_numpy()
        X_test[col] = codes.iloc[len(X) :].to_numpy()
    for col in X.columns:
        if X[col].dtype == "float64":
            X[col] = X[col].astype("float32")
            X_test[col] = X_test[col].astype("float32")
        elif X[col].dtype == "int64":
            X[col] = pd.to_numeric(X[col], downcast="integer")
            X_test[col] = pd.to_numeric(X_test[col], downcast="integer")
    return X, X_test, cat_cols


def run_cv(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    cat_cols: list[str],
    params: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        model = LGBMClassifier(
            **params,
            objective="binary",
            random_state=SEED + 101 * fold,
            n_jobs=CPU_THREADS,
            verbose=-1,
            force_col_wise=True,
        )
        model.fit(
            X.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X.iloc[va_idx], y.iloc[va_idx])],
            eval_metric="auc",
            categorical_feature=cat_cols,
            callbacks=[log_evaluation(period=0)],
        )
        pred = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = pred
        test_pred += model.predict_proba(X_test)[:, 1] / N_SPLITS
        print(f"{name} fold {fold} AUC: {roc_auc_score(y.iloc[va_idx], pred):.6f}", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"{name} OOF AUC: {auc:.6f}", flush=True)
    return oof, test_pred, auc


def optimize_blend(y: pd.Series, preds: dict[str, np.ndarray]) -> tuple[dict[str, float], float]:
    names = list(preds)
    if len(names) == 1:
        return {names[0]: 1.0}, roc_auc_score(y, preds[names[0]])
    best_auc = -1.0
    best_weights = {}
    step = 1
    if len(names) == 2:
        for w in range(0, 101, step):
            weights = [w, 100 - w]
            blend = sum((wt / 100) * preds[n] for wt, n in zip(weights, names))
            auc = roc_auc_score(y, blend)
            if auc > best_auc:
                best_auc = auc
                best_weights = {n: wt / 100 for n, wt in zip(names, weights)}
        return best_weights, best_auc
    for w1 in range(0, 101, 2):
        for w2 in range(0, 101 - w1, 2):
            weights = [w1, w2, 100 - w1 - w2]
            blend = sum((wt / 100) * preds[n] for wt, n in zip(weights, names[:3]))
            auc = roc_auc_score(y, blend)
            if auc > best_auc:
                best_auc = auc
                best_weights = {n: wt / 100 for n, wt in zip(names[:3], weights)}
    return best_weights, best_auc


def main() -> None:
    print(f"Using CPU threads: {CPU_THREADS}", flush=True)
    X, y, X_test, cat_cols, test_id = prepare_data()
    X, X_test, cat_cols = encode_categories(X, X_test, cat_cols)

    configs = {
        "lgb_fast_64": {
            "n_estimators": 550,
            "learning_rate": 0.055,
            "num_leaves": 64,
            "max_depth": 11,
            "subsample": 0.88,
            "colsample_bytree": 0.82,
            "reg_alpha": 0.15,
            "reg_lambda": 1.2,
            "min_child_samples": 55,
        },
        "lgb_fast_96": {
            "n_estimators": 650,
            "learning_rate": 0.045,
            "num_leaves": 96,
            "max_depth": 12,
            "subsample": 0.9,
            "colsample_bytree": 0.78,
            "reg_alpha": 0.25,
            "reg_lambda": 1.5,
            "min_child_samples": 70,
        },
        "lgb_fast_128": {
            "n_estimators": 750,
            "learning_rate": 0.038,
            "num_leaves": 128,
            "max_depth": -1,
            "subsample": 0.86,
            "colsample_bytree": 0.72,
            "reg_alpha": 0.4,
            "reg_lambda": 1.8,
            "min_child_samples": 95,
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

    weights, blend_auc = optimize_blend(y, oofs)
    blend_pred = sum(weights[name] * tests[name] for name in weights)
    sub_path = OUT_DIR / "submission_lgbm_cv_optimized.csv"
    pd.DataFrame({ID_COL: test_id, TARGET: blend_pred.clip(0, 1)}).to_csv(sub_path, index=False)

    metrics = {
        "scores": {k: float(v) for k, v in scores.items()},
        "blend_auc": float(blend_auc),
        "weights": {k: float(v) for k, v in weights.items()},
        "submission_file": str(sub_path),
    }
    with open(OUT_DIR / "metrics_lgbm_cv_optimized.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
