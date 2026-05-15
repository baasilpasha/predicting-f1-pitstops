import json
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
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

ORIGINAL_CANDIDATES = [
    Path("f1_strategy_dataset_v4.csv"),
    Path("playground-series-s6e5/f1_strategy_dataset_v4.csv"),
    Path("data/f1_strategy_dataset_v4.csv"),
    Path("data/raw/f1_strategy_dataset_v4.csv"),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def safe_div(a, b, eps=1e-6):
    return a / (b + eps)


def add_cross(df: pd.DataFrame, name: str, cols: list[str]) -> None:
    if set(cols).issubset(df.columns):
        value = df[cols[0]].astype(str)
        for col in cols[1:]:
            value = value + "_" + df[col].astype(str)
        df[name] = value


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["Driver", "Compound", "Race"]:
        if col in out.columns:
            out[col] = out[col].astype("string").fillna("__MISSING__").astype(str)

    if {"LapNumber", "RaceProgress"}.issubset(out.columns):
        race_progress = out["RaceProgress"].clip(lower=1e-6)
        est_total = safe_div(out["LapNumber"], race_progress).replace([np.inf, -np.inf], np.nan)
        out["EstimatedTotalLaps"] = est_total.clip(1, 120)
        out["LapsRemaining"] = (out["EstimatedTotalLaps"] - out["LapNumber"]).clip(lower=0)
        out["RemainingRaceProgress"] = 1.0 - out["RaceProgress"]
        out["LapProgress_x_LapNumber"] = out["LapNumber"] * out["RaceProgress"]
        out["Early_Race"] = (out["RaceProgress"] <= 0.25).astype(np.int8)
        out["Mid_Race"] = ((out["RaceProgress"] > 0.25) & (out["RaceProgress"] <= 0.65)).astype(np.int8)
        out["Late_Race"] = (out["RaceProgress"] > 0.65).astype(np.int8)
        out["RacePhase"] = pd.cut(
            out["RaceProgress"],
            bins=[-np.inf, 0.20, 0.40, 0.60, 0.80, np.inf],
            labels=["P1", "P2", "P3", "P4", "P5"],
        ).astype(str)
        out["LapBin"] = pd.cut(
            out["LapNumber"],
            bins=[-np.inf, 5, 10, 20, 35, 50, np.inf],
            labels=["L_000_005", "L_006_010", "L_011_020", "L_021_035", "L_036_050", "L_051_plus"],
        ).astype(str)

    if {"TyreLife", "LapNumber"}.issubset(out.columns):
        out["TyreAgeRatio"] = safe_div(out["TyreLife"], out["LapNumber"].clip(lower=1))
        out["LapPerTyreLife"] = safe_div(out["LapNumber"], out["TyreLife"] + 1)
        out["TyreLifeMinusLap"] = out["TyreLife"] - out["LapNumber"]
        out["LapMinusTyreLife"] = out["LapNumber"] - out["TyreLife"]

    if {"TyreLife", "EstimatedTotalLaps"}.issubset(out.columns):
        out["TyreAgeVsRace"] = safe_div(out["TyreLife"], out["EstimatedTotalLaps"].clip(lower=1))
    if {"TyreLife", "RaceProgress"}.issubset(out.columns):
        out["PitWindowPressure"] = out["TyreLife"] * out["RaceProgress"]
        out["TyreLife_x_RaceProgress"] = out["TyreLife"] * out["RaceProgress"]
    if {"TyreLife", "LapsRemaining"}.issubset(out.columns):
        out["TyreLife_to_LapsRemaining"] = safe_div(out["TyreLife"], out["LapsRemaining"] + 1)
        out["LapsRemaining_to_TyreLife"] = safe_div(out["LapsRemaining"], out["TyreLife"] + 1)
    if {"Stint", "TyreLife"}.issubset(out.columns):
        out["StintPressure"] = out["Stint"] * out["TyreLife"]
        out["TyreLife_x_Stint"] = out["TyreLife"] * out["Stint"]
        out["Is_First_Stint"] = (out["Stint"] == 1).astype(np.int8)
        out["Is_Late_Stint"] = (out["Stint"] >= 3).astype(np.int8)
    if {"Stint", "LapNumber"}.issubset(out.columns):
        out["Stint_x_LapNumber"] = out["Stint"] * out["LapNumber"]
    if "TyreLife" in out.columns:
        out["TyreLifeBin"] = pd.cut(
            out["TyreLife"],
            bins=[-np.inf, 3, 7, 12, 20, 30, np.inf],
            labels=["T_000_003", "T_004_007", "T_008_012", "T_013_020", "T_021_030", "T_031_plus"],
        ).astype(str)
    if "Position" in out.columns:
        out["PositionBin"] = pd.cut(
            out["Position"],
            bins=[-np.inf, 3, 8, 14, np.inf],
            labels=["front", "upper_mid", "lower_mid", "back"],
        ).astype(str)
    if {"Cumulative_Degradation", "LapNumber"}.issubset(out.columns):
        out["DegPerRaceLap"] = safe_div(out["Cumulative_Degradation"], out["LapNumber"].clip(lower=1))
    if {"Cumulative_Degradation", "TyreLife"}.issubset(out.columns):
        out["DegPerTyreLap"] = safe_div(out["Cumulative_Degradation"], out["TyreLife"].clip(lower=1))
        out["AbsDegPerTyreLap"] = safe_div(out["Cumulative_Degradation"].abs(), out["TyreLife"].clip(lower=1))
    if "Cumulative_Degradation" in out.columns:
        out["Abs_Cumulative_Degradation"] = out["Cumulative_Degradation"].abs()
        out["Positive_Degradation"] = (out["Cumulative_Degradation"] > 0).astype(np.int8)
    if "LapTime_Delta" in out.columns:
        out["DeltaAbs"] = out["LapTime_Delta"].abs()
        out["LapTimeDeltaPositive"] = (out["LapTime_Delta"] > 0).astype(np.int8)
        out["LapTimeDeltaNegative"] = (out["LapTime_Delta"] < 0).astype(np.int8)
    if {"LapTime_Delta", "TyreLife"}.issubset(out.columns):
        out["DeltaPerTyreLap"] = safe_div(out["LapTime_Delta"], out["TyreLife"].clip(lower=1))
        out["AbsDeltaPerTyreLap"] = out["DeltaPerTyreLap"].abs()
    if "Position_Change" in out.columns:
        out["Abs_Position_Change"] = out["Position_Change"].abs()
        out["Gained_Position"] = (out["Position_Change"] > 0).astype(np.int8)
        out["Lost_Position"] = (out["Position_Change"] < 0).astype(np.int8)
    if {"Position", "RaceProgress"}.issubset(out.columns):
        out["PositionPressure"] = out["Position"] * out["RaceProgress"]

    add_cross(out, "Race_Year", ["Race", "Year"])
    add_cross(out, "Compound_Stint", ["Compound", "Stint"])
    add_cross(out, "Driver_Race", ["Driver", "Race"])
    add_cross(out, "Driver_Compound", ["Driver", "Compound"])
    add_cross(out, "Race_Compound", ["Race", "Compound"])
    add_cross(out, "Race_Compound_Stint", ["Race", "Compound", "Stint"])
    add_cross(out, "Compound_RacePhase", ["Compound", "RacePhase"])
    add_cross(out, "Compound_TyreLifeBin", ["Compound", "TyreLifeBin"])
    add_cross(out, "RacePhase_TyreLifeBin", ["RacePhase", "TyreLifeBin"])
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def add_digit_features(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in numeric_cols:
        if col not in out.columns:
            continue
        values = out[col].fillna(0).astype(float).abs()
        for i in range(3):
            out[f"{col}_int_digit_{i + 1}"] = ((values // (10**i)) % 10).astype(np.int8)
        if pd.api.types.is_float_dtype(out[col]):
            for i in range(1, 3):
                out[f"{col}_dec_digit_{i}"] = ((values * (10**i)).round().astype(int) % 10).astype(np.int8)
    return out


def add_signature_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    selected = [
        "RaceProgress",
        "LapTime (s)",
        "LapTime_Delta",
        "Cumulative_Degradation",
        "TyreAgeRatio",
        "DegPerTyreLap",
        "DegPerRaceLap",
        "DeltaPerTyreLap",
        "DeltaAbs",
        "PitWindowPressure",
        "EstimatedTotalLaps",
        "LapsRemaining",
        "LapMinusTyreLife",
    ]
    for col in selected:
        if col not in out.columns:
            continue
        scaled = (out[col].fillna(0).astype(float) * 100).round().astype(int).abs()
        for i in range(5):
            new_col = f"{col}_sig_{i + 1}"
            digit = ((scaled // (10**i)) % 10).astype(np.int8)
            if digit.nunique() > 1:
                out[new_col] = digit.astype(str)
    for source_col, precision in [
        ("RaceProgress", 4),
        ("EstimatedTotalLaps", 1),
        ("TyreAgeRatio", 3),
    ]:
        if source_col in out.columns:
            out[f"{source_col}_str"] = out[source_col].round(precision).astype(str)
    return out


def add_frequency_features(frames: list[pd.DataFrame]) -> None:
    candidate_cols = [
        "Driver",
        "Race",
        "Compound",
        "Race_Year",
        "Compound_Stint",
        "Driver_Race",
        "Driver_Compound",
        "Race_Compound",
        "Race_Compound_Stint",
        "Compound_RacePhase",
        "Compound_TyreLifeBin",
        "RacePhase_TyreLifeBin",
        "LapBin",
        "TyreLifeBin",
        "PositionBin",
    ]
    cols = [col for col in candidate_cols if all(col in frame.columns for frame in frames)]
    total_rows = sum(len(frame) for frame in frames)
    for col in cols:
        values = pd.concat([frame[col].astype("string") for frame in frames], axis=0).fillna("__MISSING__")
        counts = values.value_counts(dropna=False)
        for frame in frames:
            keys = frame[col].astype("string").fillna("__MISSING__")
            frame[f"{col}_count"] = keys.map(counts).fillna(0).astype(np.int32)
            frame[f"{col}_freq"] = (frame[f"{col}_count"] / total_rows).astype(np.float32)


def add_group_statistics(frames: list[pd.DataFrame]) -> None:
    group_cols = ["Race_Year", "Race_Compound_Stint", "Driver_Race", "Compound_Stint"]
    value_cols = ["LapTime_Delta", "Position_Change", "RaceProgress", "TyreLife"]
    combined = pd.concat(
        [frame[[col for col in set(group_cols + value_cols) if col in frame.columns]].copy() for frame in frames],
        axis=0,
        ignore_index=True,
    )
    for group_col in group_cols:
        if group_col not in combined.columns:
            continue
        for value_col in value_cols:
            if value_col not in combined.columns:
                continue
            stats = combined.groupby(group_col, dropna=False)[value_col].agg(["mean", "std"])
            for frame in frames:
                keys = frame[group_col]
                mean_col = f"{value_col}_mean_by_{group_col}"
                std_col = f"{value_col}_std_by_{group_col}"
                frame[mean_col] = keys.map(stats["mean"]).astype(np.float32)
                frame[std_col] = keys.map(stats["std"]).fillna(0).astype(np.float32)
                frame[f"{value_col}_diff_mean_by_{group_col}"] = (frame[value_col] - frame[mean_col]).astype(np.float32)


def load_original() -> Optional[pd.DataFrame]:
    for path in ORIGINAL_CANDIDATES:
        if path.exists():
            original = pd.read_csv(path)
            if TARGET in original.columns:
                return original.drop(columns=["Normalized_TyreLife"], errors="ignore")
    return None


def prepare_data(include_original: bool = False):
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    original = load_original() if include_original else None

    train["IsOriginalData"] = 0
    test["IsOriginalData"] = 0
    if original is not None:
        original["IsOriginalData"] = 1

    frames = [add_base_features(train), add_base_features(test)]
    if original is not None:
        frames.append(add_base_features(original))

    digit_candidates = [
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
        "EstimatedTotalLaps",
        "LapsRemaining",
        "TyreAgeRatio",
        "DegPerTyreLap",
        "DegPerRaceLap",
        "DeltaPerTyreLap",
        "DeltaAbs",
        "PositionPressure",
        "StintPressure",
        "PitWindowPressure",
        "LapMinusTyreLife",
    ]
    digit_cols = [col for col in digit_candidates if col in frames[0].columns and col in frames[1].columns]
    frames = [add_digit_features(frame, digit_cols) for frame in frames]
    frames = [add_signature_features(frame) for frame in frames]
    add_frequency_features(frames)
    add_group_statistics(frames)

    train_fe, test_fe = frames[0], frames[1]
    original_fe = frames[2] if original is not None else None
    feature_cols = [col for col in train_fe.columns if col in test_fe.columns and col not in [ID_COL, TARGET]]
    if original_fe is not None:
        for col in feature_cols:
            if col not in original_fe.columns:
                original_fe[col] = np.nan
    cat_cols = []
    for col in feature_cols:
        if train_fe[col].dtype == "object" or pd.api.types.is_string_dtype(train_fe[col]):
            cat_cols.append(col)

    align_frames = [train_fe, test_fe] + ([original_fe] if original_fe is not None else [])
    for col in cat_cols:
        values = pd.concat([frame[col].astype("string") for frame in align_frames], axis=0)
        mode_value = values.mode().iloc[0] if len(values.mode()) else "__MISSING__"
        for frame in align_frames:
            frame[col] = frame[col].astype("string").fillna(mode_value).astype(str)

    num_cols = [col for col in feature_cols if col not in cat_cols]
    for col in num_cols:
        values = pd.concat([frame[col] for frame in align_frames], axis=0).replace([np.inf, -np.inf], np.nan)
        fill_value = values.median()
        for frame in align_frames:
            frame[col] = frame[col].replace([np.inf, -np.inf], np.nan).fillna(fill_value)
            if frame[col].dtype == "float64":
                frame[col] = frame[col].astype(np.float32)

    X = train_fe[feature_cols]
    y = train_fe[TARGET].astype(int)
    X_test = test_fe[feature_cols]
    test_id = pd.read_csv(DATA_DIR / "test.csv", usecols=[ID_COL])[ID_COL]
    if original_fe is not None:
        X_orig = original_fe[feature_cols]
        y_orig = original_fe[TARGET].astype(int)
    else:
        X_orig = None
        y_orig = None
    return X, y, X_test, X_orig, y_orig, cat_cols, test_id


def run_cv(name: str, X, y, X_test, X_orig, y_orig, cat_cols, params):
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
        model = CatBoostClassifier(**params, random_seed=SEED + 211 * fold)
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_idx, use_best_model=True)
        pred = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = pred
        test_pred += model.predict_proba(X_test)[:, 1] / N_SPLITS
        print(f"{name} fold {fold} AUC: {roc_auc_score(y_va, pred):.6f}", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"{name} OOF AUC: {auc:.6f}", flush=True)
    return oof, test_pred, auc


def main() -> None:
    seed_everything(SEED)
    include_original = os.environ.get("INCLUDE_ORIGINAL", "0") == "1"
    X, y, X_test, X_orig, y_orig, cat_cols, test_id = prepare_data(include_original=include_original)
    print(
        f"Train shape: {X.shape}; test shape: {X_test.shape}; original: {None if X_orig is None else X_orig.shape}; cat cols: {len(cat_cols)}",
        flush=True,
    )
    params = {
        "iterations": int(os.environ.get("CAT_ITERATIONS", "6000")),
        "learning_rate": float(os.environ.get("CAT_LR", "0.018")),
        "depth": int(os.environ.get("CAT_DEPTH", "8")),
        "l2_leaf_reg": float(os.environ.get("CAT_L2", "8.5")),
        "random_strength": float(os.environ.get("CAT_RANDOM_STRENGTH", "0.65")),
        "bootstrap_type": "Bayesian",
        "bagging_temperature": float(os.environ.get("CAT_BAGGING_TEMPERATURE", "0.45")),
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "auto_class_weights": "Balanced",
        "od_type": "Iter",
        "od_wait": int(os.environ.get("CAT_OD_WAIT", "500")),
        "thread_count": CPU_THREADS,
        "verbose": 300,
        "allow_writing_files": False,
    }
    suffix = "with_original" if X_orig is not None else "comp_only"
    name = f"cat_public_recipe_{suffix}"
    oof, pred, auc = run_cv(name, X, y, X_test, X_orig, y_orig, cat_cols, params)
    np.save(OUT_DIR / f"oof_{name}.npy", oof)
    np.save(OUT_DIR / f"test_{name}.npy", pred)
    sub_path = OUT_DIR / f"submission_{name}.csv"
    pd.DataFrame({ID_COL: test_id, TARGET: pred.clip(1e-7, 1 - 1e-7)}).to_csv(sub_path, index=False)
    metrics = {
        "model": name,
        "oof_auc": float(auc),
        "submission_file": str(sub_path),
        "include_original": X_orig is not None,
        "n_features": X.shape[1],
        "n_categorical": len(cat_cols),
        "params": params,
    }
    with open(OUT_DIR / f"metrics_{name}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
