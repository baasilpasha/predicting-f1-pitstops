import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


DATA_DIR = Path("playground-series-s6e5")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

TARGET = "PitNextLap"
ID_COL = "id"
SEED = 42
N_SPLITS = 3
CPU_THREADS = max(1, min(6, (os.cpu_count() or 4) - 1))


BASE_NUMERIC = [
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
]


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if col == ID_COL or df[col].dtype == "object":
            continue
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype("float32")
        elif pd.api.types.is_integer_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-6
    df["TyreLife_per_Stint"] = df["TyreLife"] / (df["Stint"] + eps)
    df["LapNumber_per_Stint"] = df["LapNumber"] / (df["Stint"] + eps)
    df["Degradation_per_Lap"] = df["Cumulative_Degradation"] / (df["LapNumber"] + eps)
    df["RaceProgress_x_TyreLife"] = df["RaceProgress"] * df["TyreLife"]
    df["Delta_x_TyreLife"] = df["LapTime_Delta"] * df["TyreLife"]
    df["PitStop_x_TyreLife"] = df["PitStop"] * df["TyreLife"]
    df["Position_x_Progress"] = df["Position"] * df["RaceProgress"]
    df["PositionChange_x_Progress"] = df["Position_Change"] * df["RaceProgress"]
    df["LapTime_x_Progress"] = df["LapTime (s)"] * df["RaceProgress"]
    df["EstimatedRaceLaps"] = df["LapNumber"] / (df["RaceProgress"] + eps)
    df["RemainingRaceLaps"] = df["EstimatedRaceLaps"] - df["LapNumber"]
    df["TyreLife_minus_Lap"] = df["TyreLife"] - df["LapNumber"]
    df["ID_mod_100"] = df[ID_COL] % 100
    df["ID_mod_1000"] = df[ID_COL] % 1000
    return df


def add_count_features(all_df: pd.DataFrame) -> pd.DataFrame:
    df = all_df.copy()
    for cols in [
        ["Driver"],
        ["Race"],
        ["Compound"],
        ["Year", "Race"],
        ["Year", "Race", "Driver"],
        ["Year", "Race", "Driver", "Stint"],
        ["Race", "Compound"],
        ["Driver", "Compound"],
    ]:
        name = "cnt_" + "_".join(cols)
        df[name] = df.groupby(cols, observed=True)[ID_COL].transform("count")
    return df


def add_sequence_features(all_df: pd.DataFrame) -> pd.DataFrame:
    df = all_df.copy()
    for c in ["Driver", "Race", "Compound"]:
        df[c] = df[c].astype("category")
    df["_CompoundCode"] = df["Compound"].cat.codes.astype("int16")

    sequence_specs = [
        ("yr_race_driver", ["Year", "Race", "Driver"]),
        ("yr_race_driver_stint", ["Year", "Race", "Driver", "Stint"]),
        ("yr_race_pos", ["Year", "Race", "Position"]),
    ]
    shift_cols = [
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
        "_CompoundCode",
    ]

    feature_blocks = []
    for prefix, keys in sequence_specs:
        ordered = df.sort_values(keys + ["LapNumber", ID_COL])
        grouped = ordered.groupby(keys, observed=True, sort=False)
        block = pd.DataFrame(index=ordered.index)
        for col in shift_cols:
            block[f"{prefix}_prev_{col}"] = grouped[col].shift(1)
            block[f"{prefix}_next_{col}"] = grouped[col].shift(-1)

        block[f"{prefix}_prev_lap_gap"] = ordered["LapNumber"] - block[f"{prefix}_prev_LapNumber"]
        block[f"{prefix}_next_lap_gap"] = block[f"{prefix}_next_LapNumber"] - ordered["LapNumber"]
        block[f"{prefix}_prev_is_adjacent"] = (block[f"{prefix}_prev_lap_gap"] == 1).astype("int8")
        block[f"{prefix}_next_is_adjacent"] = (block[f"{prefix}_next_lap_gap"] == 1).astype("int8")
        block[f"{prefix}_next_pit_adjacent"] = np.where(
            block[f"{prefix}_next_is_adjacent"].eq(1),
            block[f"{prefix}_next_PitStop"],
            -1,
        )
        block[f"{prefix}_prev_pit_adjacent"] = np.where(
            block[f"{prefix}_prev_is_adjacent"].eq(1),
            block[f"{prefix}_prev_PitStop"],
            -1,
        )
        block[f"{prefix}_tyrelife_to_next"] = block[f"{prefix}_next_TyreLife"] - ordered["TyreLife"]
        block[f"{prefix}_delta_to_next"] = block[f"{prefix}_next_LapTime_Delta"] - ordered["LapTime_Delta"]
        block[f"{prefix}_position_to_next"] = block[f"{prefix}_next_Position"] - ordered["Position"]

        next_pit_lap = ordered["LapNumber"].where(ordered["PitStop"].eq(1))
        prev_pit_lap = next_pit_lap.copy()
        block[f"{prefix}_laps_to_next_pit"] = (
            next_pit_lap.groupby([ordered[k] for k in keys], observed=True, sort=False).bfill()
            - ordered["LapNumber"]
        )
        block[f"{prefix}_laps_since_prev_pit"] = (
            ordered["LapNumber"]
            - prev_pit_lap.groupby([ordered[k] for k in keys], observed=True, sort=False).ffill()
        )
        feature_blocks.append(block.sort_index())

    df = df.drop(columns=["_CompoundCode"])
    return pd.concat([df] + feature_blocks, axis=1).copy()


def prepare_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str], pd.Series]:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train[TARGET].astype("int8")

    train["is_train"] = 1
    test["is_train"] = 0
    all_df = pd.concat([train.drop(columns=[TARGET]), test], axis=0, ignore_index=True)
    all_df = add_row_features(all_df)
    all_df = add_count_features(all_df)
    all_df = add_sequence_features(all_df)
    all_df = _downcast(all_df)

    feature_cols = [c for c in all_df.columns if c != "is_train"]
    train_x = all_df.loc[all_df["is_train"].eq(1), feature_cols].reset_index(drop=True)
    test_x = all_df.loc[all_df["is_train"].eq(0), feature_cols].reset_index(drop=True)
    test_id = test_x[ID_COL].copy()
    cat_cols = [c for c in feature_cols if train_x[c].dtype.name in ("object", "category")]
    return train_x, y, test_x, cat_cols, test_id


def train_lgbm(name: str, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, cat_cols: list[str], params: dict):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        X_te = X_test.copy()
        for col in cat_cols:
            X_tr[col] = X_tr[col].astype("category")
            X_va[col] = X_va[col].astype("category")
            X_te[col] = X_te[col].astype("category")
        model = LGBMClassifier(**params, random_state=SEED + fold, n_jobs=CPU_THREADS, verbose=-1)
        model.fit(
            X_tr,
            y.iloc[tr_idx],
            eval_set=[(X_va, y.iloc[va_idx])],
            eval_metric="auc",
            categorical_feature=cat_cols,
        )
        pred = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = pred
        test_pred += model.predict_proba(X_te)[:, 1] / N_SPLITS
        print(f"{name} fold {fold} AUC: {roc_auc_score(y.iloc[va_idx], pred):.6f}")
    auc = roc_auc_score(y, oof)
    print(f"{name} OOF AUC: {auc:.6f}")
    return oof, test_pred, auc


def train_cat(name: str, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, cat_cols: list[str], params: dict):
    feature_cols = list(X.columns)
    cat_idx = [feature_cols.index(c) for c in cat_cols]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    te_pool = Pool(X_test, cat_features=cat_idx)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        tr_pool = Pool(X.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat_idx)
        va_pool = Pool(X.iloc[va_idx], y.iloc[va_idx], cat_features=cat_idx)
        model = CatBoostClassifier(**params, random_seed=SEED + fold)
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        pred = model.predict_proba(va_pool)[:, 1]
        oof[va_idx] = pred
        test_pred += model.predict_proba(te_pool)[:, 1] / N_SPLITS
        print(f"{name} fold {fold} AUC: {roc_auc_score(y.iloc[va_idx], pred):.6f}")
    auc = roc_auc_score(y, oof)
    print(f"{name} OOF AUC: {auc:.6f}")
    return oof, test_pred, auc


def optimize_blend(y: pd.Series, preds: dict[str, np.ndarray]) -> tuple[dict[str, float], float]:
    names = list(preds)
    best_auc = -1.0
    best_weights: dict[str, float] = {}

    def visit(i: int, remaining: int, current: list[int]) -> None:
        nonlocal best_auc, best_weights
        if i == len(names) - 1:
            weights = current + [remaining]
            blend = sum((w / 100) * preds[n] for w, n in zip(weights, names))
            auc = roc_auc_score(y, blend)
            if auc > best_auc:
                best_auc = auc
                best_weights = {n: w / 100 for n, w in zip(names, weights)}
            return
        for w in range(0, remaining + 1, 2):
            visit(i + 1, remaining - w, current + [w])

    visit(0, 100, [])
    return best_weights, best_auc


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
    print(f"Using CPU threads: {CPU_THREADS}")
    X, y, X_test, cat_cols, test_id = prepare_data()
    print(f"Train shape: {X.shape}; test shape: {X_test.shape}; cat cols: {cat_cols}")

    model_oof: dict[str, np.ndarray] = {}
    model_test: dict[str, np.ndarray] = {}
    model_auc: dict[str, float] = {}

    lgb_params = {
        "lgb_seq_a": {
            "objective": "binary",
            "n_estimators": 900,
            "learning_rate": 0.045,
            "num_leaves": 96,
            "max_depth": 12,
            "subsample": 0.9,
            "colsample_bytree": 0.82,
            "reg_alpha": 0.15,
            "reg_lambda": 1.2,
            "min_child_samples": 45,
        },
        "lgb_seq_b": {
            "objective": "binary",
            "n_estimators": 1200,
            "learning_rate": 0.035,
            "num_leaves": 128,
            "max_depth": -1,
            "subsample": 0.86,
            "colsample_bytree": 0.75,
            "reg_alpha": 0.3,
            "reg_lambda": 1.5,
            "min_child_samples": 70,
        },
    }
    for name, params in lgb_params.items():
        oof, pred, auc = train_lgbm(name, X, y, X_test, cat_cols, params)
        model_oof[name] = oof
        model_test[name] = pred
        model_auc[name] = auc

    cat_params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 1200,
        "learning_rate": 0.045,
        "depth": 8,
        "l2_leaf_reg": 7.0,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.86,
        "random_strength": 0.7,
        "od_type": "Iter",
        "od_wait": 100,
        "thread_count": CPU_THREADS,
        "verbose": 200,
        "allow_writing_files": False,
    }
    oof, pred, auc = train_cat("cat_seq_a", X, y, X_test, cat_cols, cat_params)
    model_oof["cat_seq_a"] = oof
    model_test["cat_seq_a"] = pred
    model_auc["cat_seq_a"] = auc

    weights, blend_auc = optimize_blend(y, model_oof)
    print(f"Blend weights: {weights}")
    print(f"Blend OOF AUC: {blend_auc:.6f}")
    blended = sum(weights[name] * model_test[name] for name in weights)

    submission = pd.DataFrame({ID_COL: test_id, TARGET: blended.clip(0, 1)})
    sub_path = OUT_DIR / "submission_sequence_ensemble.csv"
    submission.to_csv(sub_path, index=False)

    metrics = {
        "n_splits": N_SPLITS,
        "model_aucs": {k: float(v) for k, v in model_auc.items()},
        "blend_auc": float(blend_auc),
        "weights": {k: float(v) for k, v in weights.items()},
        "submission_file": str(sub_path),
        "features": list(X.columns),
    }
    with open(OUT_DIR / "metrics_sequence_ensemble.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {sub_path}")


if __name__ == "__main__":
    main()
