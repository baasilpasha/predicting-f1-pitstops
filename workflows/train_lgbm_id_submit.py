import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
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
    df["ID_mod_100"] = df[ID_COL] % 100
    df["ID_mod_1000"] = df[ID_COL] % 1000
    return df


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    train = add_features(train)
    test = add_features(test)

    y = train[TARGET].astype(int).values
    feature_cols = [c for c in train.columns if c != TARGET]  # keep id intentionally
    cat_cols = [c for c in feature_cols if train[c].dtype == "object"]

    X = train[feature_cols]
    X_test = test[feature_cols]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)

    params = {
        "objective": "binary",
        "n_estimators": 800,
        "learning_rate": 0.05,
        "num_leaves": 96,
        "max_depth": 12,
        "subsample": 0.9,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.15,
        "reg_lambda": 1.0,
        "min_child_samples": 40,
        "random_state": SEED,
        "n_jobs": 4,
        "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_te = X_test.copy()

        for c in cat_cols:
            X_tr[c] = X_tr[c].astype("category")
            X_va[c] = X_va[c].astype("category")
            X_te[c] = X_te[c].astype("category")

        model = LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            categorical_feature=cat_cols,
        )

        pred_va = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = pred_va
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(f"Fold {fold} AUC: {roc_auc_score(y_va, pred_va):.6f}")

    auc = roc_auc_score(y, oof)
    print(f"LGBM+ID OOF AUC: {auc:.6f}")

    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_pred.clip(0, 1)})
    sub_path = OUT_DIR / "submission_lgbm_id.csv"
    submission.to_csv(sub_path, index=False)

    with open(OUT_DIR / "metrics_lgbm_id.json", "w", encoding="utf-8") as f:
        json.dump({"oof_auc": float(auc), "submission_file": str(sub_path)}, f, indent=2)

    print(f"Saved submission to {sub_path}")


if __name__ == "__main__":
    main()
