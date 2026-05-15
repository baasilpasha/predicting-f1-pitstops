import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from train_public_recipe_cv import DATA_DIR, ID_COL, OUT_DIR, SEED, TARGET, prepare_data as prepare_public
from train_sequence_ensemble import add_count_features, add_row_features, add_sequence_features, _downcast


N_SPLITS = 3
CPU_THREADS = max(1, min(6, (os.cpu_count() or 4) - 1))


def sequence_block_for_all(include_original: bool = True):
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    train["is_train"] = 1
    test["is_train"] = 0
    frames = [train.drop(columns=[TARGET]), test]

    original_rows = None
    if include_original:
        original_path = Path("data/raw/f1_strategy_dataset_v4.csv")
        if original_path.exists():
            original = pd.read_csv(original_path).drop(columns=["Normalized_TyreLife"], errors="ignore")
            original_rows = len(original)
            original = original.drop(columns=[TARGET])
            original[ID_COL] = -np.arange(1, len(original) + 1)
            original["is_train"] = 2
            frames.append(original)

    all_df = pd.concat(frames, axis=0, ignore_index=True)
    all_df = add_row_features(all_df)
    all_df = add_count_features(all_df)
    all_df = add_sequence_features(all_df)
    all_df = _downcast(all_df)

    drop_cols = {
        "is_train",
        ID_COL,
        "Driver",
        "Compound",
        "Race",
        "Year",
        "PitStop",
        "LapNumber",
        "Stint",
        "TyreLife",
        "Position",
        "LapTime (s)",
        "LapTime_Delta",
        "Cumulative_Degradation",
        "RaceProgress",
        "Position_Change",
    }
    seq_cols = [c for c in all_df.columns if c not in drop_cols]
    seq_cols = [c for c in seq_cols if c.startswith(("cnt_", "yr_race_", "TyreLife_", "LapNumber_", "Degradation_", "RaceProgress_", "Delta_", "PitStop_", "Position_", "PositionChange_", "LapTime_", "Estimated", "Remaining", "ID_mod"))]
    renamed = {c: f"seq_{c}" for c in seq_cols}

    train_seq = all_df.loc[all_df["is_train"].eq(1), seq_cols].rename(columns=renamed).reset_index(drop=True)
    test_seq = all_df.loc[all_df["is_train"].eq(0), seq_cols].rename(columns=renamed).reset_index(drop=True)
    orig_seq = None
    if original_rows is not None:
        orig_seq = all_df.loc[all_df["is_train"].eq(2), seq_cols].rename(columns=renamed).reset_index(drop=True)
    return train_seq, test_seq, orig_seq


def prepare_hybrid():
    X, y, X_test, X_orig, y_orig, cat_cols, test_id = prepare_public(include_original=True)
    train_seq, test_seq, orig_seq = sequence_block_for_all(include_original=True)
    X = pd.concat([X.reset_index(drop=True), train_seq], axis=1).copy()
    X_test = pd.concat([X_test.reset_index(drop=True), test_seq], axis=1).copy()
    if X_orig is not None and orig_seq is not None:
        X_orig = pd.concat([X_orig.reset_index(drop=True), orig_seq], axis=1).copy()
    return X, y, X_test, X_orig, y_orig, cat_cols, test_id


def run_cv(name, X, y, X_test, X_orig, y_orig, cat_cols, params):
    cat_idx = [X.columns.get_loc(col) for col in cat_cols]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr = X.iloc[tr_idx].reset_index(drop=True)
        y_tr = y.iloc[tr_idx].reset_index(drop=True)
        if X_orig is not None and y_orig is not None:
            X_tr = pd.concat([X_tr, X_orig.reset_index(drop=True)], axis=0, ignore_index=True)
            y_tr = pd.concat([y_tr, y_orig.reset_index(drop=True)], axis=0, ignore_index=True)
        X_va = X.iloc[va_idx].reset_index(drop=True)
        y_va = y.iloc[va_idx].reset_index(drop=True)
        model = CatBoostClassifier(**params, random_seed=SEED + 307 * fold)
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_idx, use_best_model=True)
        pred = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = pred
        test_pred += model.predict_proba(X_test)[:, 1] / N_SPLITS
        print(f"{name} fold {fold} AUC: {roc_auc_score(y_va, pred):.6f}", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"{name} OOF AUC: {auc:.6f}", flush=True)
    return oof, test_pred, auc


def main() -> None:
    X, y, X_test, X_orig, y_orig, cat_cols, test_id = prepare_hybrid()
    print(
        f"Train shape: {X.shape}; test shape: {X_test.shape}; original: {None if X_orig is None else X_orig.shape}; cat cols: {len(cat_cols)}",
        flush=True,
    )
    params = {
        "iterations": int(os.environ.get("CAT_ITERATIONS", "5000")),
        "learning_rate": float(os.environ.get("CAT_LR", "0.02")),
        "depth": int(os.environ.get("CAT_DEPTH", "8")),
        "l2_leaf_reg": float(os.environ.get("CAT_L2", "9.0")),
        "random_strength": float(os.environ.get("CAT_RANDOM_STRENGTH", "0.75")),
        "bootstrap_type": "Bayesian",
        "bagging_temperature": float(os.environ.get("CAT_BAGGING_TEMPERATURE", "0.5")),
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "auto_class_weights": "Balanced",
        "od_type": "Iter",
        "od_wait": int(os.environ.get("CAT_OD_WAIT", "500")),
        "thread_count": CPU_THREADS,
        "verbose": 300,
        "allow_writing_files": False,
    }
    name = "cat_hybrid_public_sequence_original"
    oof, pred, auc = run_cv(name, X, y, X_test, X_orig, y_orig, cat_cols, params)
    np.save(OUT_DIR / f"oof_{name}.npy", oof)
    np.save(OUT_DIR / f"test_{name}.npy", pred)
    sub_path = OUT_DIR / f"submission_{name}.csv"
    pd.DataFrame({ID_COL: test_id, TARGET: pred.clip(1e-7, 1 - 1e-7)}).to_csv(sub_path, index=False)
    metrics = {
        "model": name,
        "oof_auc": float(auc),
        "submission_file": str(sub_path),
        "n_features": X.shape[1],
        "n_categorical": len(cat_cols),
        "params": params,
    }
    with open(OUT_DIR / f"metrics_{name}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
