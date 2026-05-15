import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


DATA_DIR = Path("playground-series-s6e5")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

TARGET = "PitNextLap"
ID_COL = "id"
SEED = 42
N_SPLITS = 2


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TyreLife_per_Stint"] = df["TyreLife"] / (df["Stint"] + 1e-6)
    df["LapNumber_per_Stint"] = df["LapNumber"] / (df["Stint"] + 1e-6)
    df["Degradation_per_Lap"] = df["Cumulative_Degradation"] / (df["LapNumber"] + 1e-6)
    df["RaceProgress_x_TyreLife"] = df["RaceProgress"] * df["TyreLife"]
    df["Delta_x_TyreLife"] = df["LapTime_Delta"] * df["TyreLife"]
    df["PositionChange_x_Progress"] = df["Position_Change"] * df["RaceProgress"]
    df["LapTime_x_Progress"] = df["LapTime (s)"] * df["RaceProgress"]
    return df


def run_cv_and_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = train_df[TARGET].astype(int).values
    feature_cols = [c for c in train_df.columns if c not in [TARGET, ID_COL]]
    cat_cols = [c for c in feature_cols if train_df[c].dtype == "object"]
    cat_idx = [feature_cols.index(c) for c in cat_cols]

    X = train_df[feature_cols]
    X_test = test_df[feature_cols]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)

    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 800,
        "learning_rate": 0.06,
        "depth": 8,
        "l2_leaf_reg": 8,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.85,
        "random_strength": 0.8,
        "od_type": "Iter",
        "od_wait": 80,
        "thread_count": 6,
        "verbose": 200,
    }

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]
        tr_pool = Pool(X_tr, y_tr, cat_features=cat_idx)
        va_pool = Pool(X_va, y_va, cat_features=cat_idx)
        te_pool = Pool(X_test, cat_features=cat_idx)

        model = CatBoostClassifier(**params, random_seed=SEED + fold)
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

        fold_pred = model.predict_proba(va_pool)[:, 1]
        oof[va_idx] = fold_pred
        test_pred += model.predict_proba(te_pool)[:, 1] / N_SPLITS
        print(f"Fold {fold} AUC: {roc_auc_score(y_va, fold_pred):.6f}")

    return oof, test_pred


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    train = add_features(train)
    test = add_features(test)

    oof, test_pred = run_cv_and_predict(train, test)
    auc = roc_auc_score(train[TARGET].values, oof)
    print(f"CatBoost OOF AUC: {auc:.6f}")

    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_pred.clip(0, 1)})
    submission_path = OUT_DIR / "submission_catboost_strong.csv"
    submission.to_csv(submission_path, index=False)

    metrics = {
        "model": "catboost_strong",
        "oof_auc": float(auc),
        "submission_file": str(submission_path),
    }
    with open(OUT_DIR / "metrics_catboost_strong.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved submission to {submission_path}")
    print("Saved metrics to outputs/metrics_catboost_strong.json")


if __name__ == "__main__":
    main()
