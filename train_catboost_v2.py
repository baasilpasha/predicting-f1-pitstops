import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from train_sequence_ensemble import (
    DATA_DIR,
    ID_COL,
    OUT_DIR,
    SEED,
    TARGET,
    _downcast,
    add_count_features,
    add_row_features,
    add_sequence_features,
)


N_SPLITS = 3
CPU_THREADS = max(1, min(6, (os.cpu_count() or 4) - 1))


def add_interaction_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Year_str"] = df["Year"].astype(str)
    specs = {
        "Driver_Race": ["Driver", "Race"],
        "Driver_Compound": ["Driver", "Compound"],
        "Race_Compound": ["Race", "Compound"],
        "Year_Race": ["Year_str", "Race"],
        "Year_Race_Compound": ["Year_str", "Race", "Compound"],
        "Driver_Race_Compound": ["Driver", "Race", "Compound"],
        "Year_Driver_Race": ["Year_str", "Driver", "Race"],
    }
    for name, cols in specs.items():
        value = df[cols[0]].astype(str)
        for col in cols[1:]:
            value = value + "__" + df[col].astype(str)
        df[name] = value.astype("category")
    df = df.drop(columns=["Year_str"])
    return df


def add_group_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = [
        "TyreLife",
        "LapNumber",
        "LapTime (s)",
        "LapTime_Delta",
        "Cumulative_Degradation",
        "RaceProgress",
        "Position",
        "Position_Change",
        "RemainingRaceLaps",
    ]
    group_specs = {
        "yr_race": ["Year", "Race"],
        "race_comp": ["Race", "Compound"],
        "driver_comp": ["Driver", "Compound"],
        "yr_race_comp_stint": ["Year", "Race", "Compound", "Stint"],
    }
    blocks = []
    for prefix, keys in group_specs.items():
        grouped = df.groupby(keys, observed=True, sort=False)
        block = pd.DataFrame(index=df.index)
        for col in numeric_cols:
            mean_name = f"{prefix}_{col}_mean"
            std_name = f"{prefix}_{col}_std"
            diff_name = f"{prefix}_{col}_diff"
            block[mean_name] = grouped[col].transform("mean")
            block[std_name] = grouped[col].transform("std").fillna(0)
            block[diff_name] = df[col] - block[mean_name]
        blocks.append(block)
    return pd.concat([df] + blocks, axis=1).copy()


def prepare_data_v2() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str], pd.Series]:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train[TARGET].astype("int8")

    train["is_train"] = 1
    test["is_train"] = 0
    all_df = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)
    all_df = add_row_features(all_df)
    all_df = add_count_features(all_df)
    all_df = add_sequence_features(all_df)
    all_df = add_interaction_categories(all_df)
    all_df = add_group_stats(all_df)
    all_df = _downcast(all_df)

    feature_cols = [c for c in all_df.columns if c != "is_train"]
    train_x = all_df.loc[all_df["is_train"].eq(1), feature_cols].reset_index(drop=True)
    test_x = all_df.loc[all_df["is_train"].eq(0), feature_cols].reset_index(drop=True)
    test_id = test_x[ID_COL].copy()
    cat_cols = [c for c in feature_cols if train_x[c].dtype.name in ("object", "category")]
    return train_x, y, test_x, cat_cols, test_id


def run_cv(name: str, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, cat_cols: list[str], params: dict):
    feature_cols = list(X.columns)
    cat_idx = [feature_cols.index(c) for c in cat_cols]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    test_pool = Pool(X_test, cat_features=cat_idx)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        train_pool = Pool(X.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat_idx)
        valid_pool = Pool(X.iloc[va_idx], y.iloc[va_idx], cat_features=cat_idx)
        model = CatBoostClassifier(**params, random_seed=SEED + 131 * fold)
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
    X, y, X_test, cat_cols, test_id = prepare_data_v2()
    print(f"Train shape: {X.shape}; test shape: {X_test.shape}; cat cols: {len(cat_cols)}", flush=True)

    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 3600,
        "learning_rate": 0.026,
        "depth": 9,
        "l2_leaf_reg": 11.0,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.84,
        "random_strength": 1.0,
        "od_type": "Iter",
        "od_wait": 260,
        "thread_count": CPU_THREADS,
        "verbose": 250,
        "allow_writing_files": False,
    }

    name = "cat_v2_interactions_stats"
    oof, pred, auc = run_cv(name, X, y, X_test, cat_cols, params)
    np.save(OUT_DIR / f"oof_{name}.npy", oof)
    np.save(OUT_DIR / f"test_{name}.npy", pred)

    sub_path = OUT_DIR / "submission_catboost_v2.csv"
    pd.DataFrame({ID_COL: test_id, TARGET: pred.clip(0, 1)}).to_csv(sub_path, index=False)
    metrics = {"model": name, "oof_auc": float(auc), "submission_file": str(sub_path), "n_features": X.shape[1]}
    with open(OUT_DIR / "metrics_catboost_v2.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
