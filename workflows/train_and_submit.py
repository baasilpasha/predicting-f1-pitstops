import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


DATA_DIR = Path("playground-series-s6e5")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

SEED = 42
N_SPLITS = 2
TARGET = "PitNextLap"
ID_COL = "id"
CPU_THREADS = max(1, (os.cpu_count() or 8) - 1)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Mild domain-inspired transformations that are robust on synthetic data.
    df["TyreLife_per_Stint"] = df["TyreLife"] / (df["Stint"] + 1e-6)
    df["LapNumber_per_Stint"] = df["LapNumber"] / (df["Stint"] + 1e-6)
    df["Degradation_per_Lap"] = df["Cumulative_Degradation"] / (df["LapNumber"] + 1e-6)
    df["RaceProgress_x_TyreLife"] = df["RaceProgress"] * df["TyreLife"]
    df["Delta_x_TyreLife"] = df["LapTime_Delta"] * df["TyreLife"]
    df["PitStop_x_TyreLife"] = df["PitStop"] * df["TyreLife"]
    df["Position_x_Progress"] = df["Position"] * df["RaceProgress"]
    df["PositionChange_x_Progress"] = df["Position_Change"] * df["RaceProgress"]
    df["LapTime_x_Progress"] = df["LapTime (s)"] * df["RaceProgress"]
    return df


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c == ID_COL:
            continue
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
        elif df[c].dtype == "int64":
            df[c] = df[c].astype("int32")
    return df


def optimize_blend(y_true: np.ndarray, preds: dict[str, np.ndarray]) -> tuple[dict[str, float], float]:
    names = list(preds.keys())
    best_auc = -1.0
    best_weights = None
    grid = np.arange(0.0, 1.01, 0.05)
    if len(names) == 2:
        for w1 in grid:
            w2 = 1.0 - w1
            blend = w1 * preds[names[0]] + w2 * preds[names[1]]
            auc = roc_auc_score(y_true, blend)
            if auc > best_auc:
                best_auc = auc
                best_weights = {names[0]: w1, names[1]: w2}
    else:
        for w1 in grid:
            for w2 in grid:
                w3 = 1.0 - w1 - w2
                if w3 < 0:
                    continue
                blend = w1 * preds[names[0]] + w2 * preds[names[1]] + w3 * preds[names[2]]
                auc = roc_auc_score(y_true, blend)
                if auc > best_auc:
                    best_auc = auc
                    best_weights = {names[0]: w1, names[1]: w2, names[2]: w3}
    return best_weights, best_auc


def train_lgbm_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    categorical_cols: list[str],
    params: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_te = X_test.copy()

        for c in categorical_cols:
            X_tr[c] = X_tr[c].astype("category")
            X_va[c] = X_va[c].astype("category")
            X_te[c] = X_te[c].astype("category")

        model = LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[],
            categorical_feature=categorical_cols,
        )

        oof[va_idx] = model.predict_proba(X_va)[:, 1]
        test_preds += model.predict_proba(X_te)[:, 1] / N_SPLITS
        fold_auc = roc_auc_score(y_va, oof[va_idx])
        print(f"Fold {fold} AUC: {fold_auc:.6f}")

    return oof, test_preds, roc_auc_score(y, oof)


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
    print(f"Using CPU threads: {CPU_THREADS}")

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    train = add_features(train)
    test = add_features(test)
    train = optimize_dtypes(train)
    test = optimize_dtypes(test)

    y = train[TARGET].astype(int).values
    X = train.drop(columns=[TARGET])
    X_test = test.copy()

    categorical_cols = [c for c in X.columns if X[c].dtype == "object"]
    all_features = [c for c in X.columns if c != ID_COL]
    X_model = X[all_features]
    X_test_model = X_test[all_features]

    candidate_params = {
        "lgb_v1": {
            "objective": "binary",
            "n_estimators": 700,
            "learning_rate": 0.05,
            "num_leaves": 64,
            "max_depth": 10,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.2,
            "reg_lambda": 1.2,
            "min_child_samples": 50,
            "random_state": SEED,
            "n_jobs": CPU_THREADS,
            "verbose": -1,
        },
        "lgb_v2": {
            "objective": "binary",
            "n_estimators": 900,
            "learning_rate": 0.04,
            "num_leaves": 96,
            "max_depth": 12,
            "subsample": 0.9,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.15,
            "reg_lambda": 1.0,
            "min_child_samples": 40,
            "random_state": SEED + 11,
            "n_jobs": CPU_THREADS,
            "verbose": -1,
        },
    }

    oof_store = {}
    test_store = {}
    for name, params in candidate_params.items():
        print(f"\nTraining {name}")
        oof, test_pred, auc = train_lgbm_cv(X_model, y, X_test_model, categorical_cols, params)
        oof_store[name] = oof
        test_store[name] = test_pred
        print(f"{name} OOF AUC: {auc:.6f}")

    weights, auc_blend = optimize_blend(y, oof_store)
    print(f"Best blend weights: {weights}")
    print(f"Blend OOF AUC: {auc_blend:.6f}")
    test_blend = sum(weights[k] * test_store[k] for k in weights)

    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_blend.clip(0, 1)})
    sub_path = OUT_DIR / "submission_best.csv"
    submission.to_csv(sub_path, index=False)

    metrics = {
        "auc_blend": float(auc_blend),
        "weights": {k: float(v) for k, v in weights.items()},
        "model_aucs": {k: float(roc_auc_score(y, v)) for k, v in oof_store.items()},
        "submission_file": str(sub_path),
    }
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved submission to {sub_path}")
    print(f"Saved metrics to {OUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
