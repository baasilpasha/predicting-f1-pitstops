from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .leakage import drop_forbidden_columns


BASE_CAT_COLS = ["Driver", "Compound", "Race"]


def safe_div(a, b, eps: float = 1e-6):
    return a / (b + eps)


def add_cross(df: pd.DataFrame, name: str, cols: list[str]) -> None:
    if set(cols).issubset(df.columns):
        value = df[cols[0]].astype(str)
        for col in cols[1:]:
            value = value + "_" + df[col].astype(str)
        df[name] = value


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    out = drop_forbidden_columns(df).copy()
    for col in BASE_CAT_COLS:
        if col in out.columns:
            out[col] = out[col].astype("string").fillna("__MISSING__").astype(str)
    if {"LapNumber", "RaceProgress"}.issubset(out.columns):
        progress = out["RaceProgress"].clip(lower=1e-6)
        out["EstimatedTotalLaps"] = safe_div(out["LapNumber"], progress).replace([np.inf, -np.inf], np.nan).clip(1, 120)
        out["LapsRemaining"] = (out["EstimatedTotalLaps"] - out["LapNumber"]).clip(lower=0)
        out["RemainingRaceProgress"] = 1.0 - out["RaceProgress"]
        out["Early_Race"] = (out["RaceProgress"] <= 0.25).astype(np.int8)
        out["Mid_Race"] = ((out["RaceProgress"] > 0.25) & (out["RaceProgress"] <= 0.65)).astype(np.int8)
        out["Late_Race"] = (out["RaceProgress"] > 0.65).astype(np.int8)
        out["RacePhase"] = pd.cut(out["RaceProgress"], [-np.inf, .2, .4, .6, .8, np.inf], labels=["P1", "P2", "P3", "P4", "P5"]).astype(str)
        out["LapBin"] = pd.cut(out["LapNumber"], [-np.inf, 5, 10, 20, 35, 50, np.inf], labels=["L_000_005", "L_006_010", "L_011_020", "L_021_035", "L_036_050", "L_051_plus"]).astype(str)
    if {"TyreLife", "LapNumber"}.issubset(out.columns):
        out["TyreAgeRatio"] = safe_div(out["TyreLife"], out["LapNumber"].clip(lower=1))
        out["LapPerTyreLife"] = safe_div(out["LapNumber"], out["TyreLife"] + 1)
        out["TyreLifeMinusLap"] = out["TyreLife"] - out["LapNumber"]
        out["LapMinusTyreLife"] = out["LapNumber"] - out["TyreLife"]
    if {"TyreLife", "RaceProgress"}.issubset(out.columns):
        out["PitWindowPressure"] = out["TyreLife"] * out["RaceProgress"]
        out["TyreLife_x_RaceProgress"] = out["TyreLife"] * out["RaceProgress"]
    if {"Stint", "TyreLife"}.issubset(out.columns):
        out["StintPressure"] = out["Stint"] * out["TyreLife"]
        out["TyreLife_x_Stint"] = out["TyreLife"] * out["Stint"]
        out["Is_First_Stint"] = (out["Stint"] == 1).astype(np.int8)
        out["Is_Late_Stint"] = (out["Stint"] >= 3).astype(np.int8)
    if "TyreLife" in out.columns:
        out["TyreLifeBin"] = pd.cut(out["TyreLife"], [-np.inf, 3, 7, 12, 20, 30, np.inf], labels=["T_000_003", "T_004_007", "T_008_012", "T_013_020", "T_021_030", "T_031_plus"]).astype(str)
    if "Position" in out.columns:
        out["PositionBin"] = pd.cut(out["Position"], [-np.inf, 3, 8, 14, np.inf], labels=["front", "upper_mid", "lower_mid", "back"]).astype(str)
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
    if {"Position", "RaceProgress"}.issubset(out.columns):
        out["PositionPressure"] = out["Position"] * out["RaceProgress"]
    for name, cols in {
        "Race_Year": ["Race", "Year"],
        "Compound_Stint": ["Compound", "Stint"],
        "Driver_Race": ["Driver", "Race"],
        "Driver_Compound": ["Driver", "Compound"],
        "Race_Compound": ["Race", "Compound"],
        "Race_Compound_Stint": ["Race", "Compound", "Stint"],
        "Compound_RacePhase": ["Compound", "RacePhase"],
        "Compound_TyreLifeBin": ["Compound", "TyreLifeBin"],
        "RacePhase_TyreLifeBin": ["RacePhase", "TyreLifeBin"],
    }.items():
        add_cross(out, name, cols)
    return out.replace([np.inf, -np.inf], np.nan)


def add_digit_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    blocks = []
    for col in cols:
        if col not in df.columns:
            continue
        values = df[col].fillna(0).astype(float).abs()
        block = pd.DataFrame(index=df.index)
        for i in range(3):
            block[f"{col}_int_digit_{i+1}"] = ((values // (10 ** i)) % 10).astype(np.int8)
        if pd.api.types.is_float_dtype(df[col]):
            for i in range(1, 3):
                block[f"{col}_dec_digit_{i}"] = ((values * (10 ** i)).round().astype(int) % 10).astype(np.int8)
        blocks.append(block)
    return pd.concat([df] + blocks, axis=1).copy() if blocks else df


def add_signature_features(df: pd.DataFrame) -> pd.DataFrame:
    selected = ["RaceProgress", "LapTime (s)", "LapTime_Delta", "Cumulative_Degradation", "TyreAgeRatio", "DegPerTyreLap", "DegPerRaceLap", "DeltaAbs", "PitWindowPressure", "EstimatedTotalLaps", "LapsRemaining", "LapMinusTyreLife"]
    blocks = []
    block = pd.DataFrame(index=df.index)
    for col in selected:
        if col not in df.columns:
            continue
        scaled = (df[col].fillna(0).astype(float) * 100).round().astype(int).abs()
        for i in range(5):
            digit = ((scaled // (10 ** i)) % 10).astype(np.int8)
            if digit.nunique() > 1:
                block[f"{col}_sig_{i+1}"] = digit.astype(str)
    for col, precision in [("RaceProgress", 4), ("EstimatedTotalLaps", 1), ("TyreAgeRatio", 3)]:
        if col in df.columns:
            block[f"{col}_str"] = df[col].round(precision).astype(str)
    if len(block.columns):
        blocks.append(block)
    return pd.concat([df] + blocks, axis=1).copy() if blocks else df


def add_frequency_and_stats(frames: list[pd.DataFrame]) -> None:
    freq_cols = ["Driver", "Race", "Compound", "Race_Year", "Compound_Stint", "Driver_Race", "Driver_Compound", "Race_Compound", "Race_Compound_Stint", "Compound_RacePhase", "Compound_TyreLifeBin", "RacePhase_TyreLifeBin", "LapBin", "TyreLifeBin", "PositionBin"]
    freq_cols = [c for c in freq_cols if all(c in f.columns for f in frames)]
    total = sum(len(f) for f in frames)
    for col in freq_cols:
        counts = pd.concat([f[col].astype("string") for f in frames]).fillna("__MISSING__").value_counts()
        for f in frames:
            keys = f[col].astype("string").fillna("__MISSING__")
            f[f"{col}_count"] = keys.map(counts).fillna(0).astype(np.int32)
            f[f"{col}_freq"] = (f[f"{col}_count"] / total).astype(np.float32)
    group_cols = ["Race_Year", "Race_Compound_Stint", "Driver_Race", "Compound_Stint"]
    value_cols = ["LapTime_Delta", "Position_Change", "RaceProgress", "TyreLife"]
    combined = pd.concat([f[[c for c in set(group_cols + value_cols) if c in f.columns]] for f in frames], ignore_index=True)
    for group_col in group_cols:
        if group_col not in combined.columns:
            continue
        for value_col in value_cols:
            if value_col not in combined.columns:
                continue
            stats = combined.groupby(group_col, dropna=False)[value_col].agg(["mean", "std"])
            for f in frames:
                mean = f[group_col].map(stats["mean"]).astype(np.float32)
                f[f"{value_col}_mean_by_{group_col}"] = mean
                f[f"{value_col}_std_by_{group_col}"] = f[group_col].map(stats["std"]).fillna(0).astype(np.float32)
                f[f"{value_col}_diff_mean_by_{group_col}"] = (f[value_col] - mean).astype(np.float32)


def build_features(train: pd.DataFrame, test: pd.DataFrame, original: Optional[pd.DataFrame], target: str, id_col: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, Optional[pd.DataFrame], Optional[pd.Series], list[str]]:
    frames = [add_base_features(train), add_base_features(test)]
    if original is not None and target in original.columns:
        frames.append(add_base_features(original))
    digit_cols = [c for c in ["Year", "PitStop", "LapNumber", "Stint", "TyreLife", "Position", "LapTime (s)", "LapTime_Delta", "Cumulative_Degradation", "RaceProgress", "Position_Change", "EstimatedTotalLaps", "LapsRemaining", "TyreAgeRatio", "DegPerTyreLap", "DegPerRaceLap", "DeltaAbs", "PositionPressure", "StintPressure", "PitWindowPressure", "LapMinusTyreLife"] if c in frames[0].columns]
    frames = [add_signature_features(add_digit_features(f, digit_cols)) for f in frames]
    add_frequency_and_stats(frames)
    train_fe, test_fe = frames[0], frames[1]
    orig_fe = frames[2] if len(frames) > 2 else None
    feature_cols = [c for c in train_fe.columns if c in test_fe.columns and c not in [target, id_col]]
    if orig_fe is not None:
        for col in feature_cols:
            if col not in orig_fe.columns:
                orig_fe[col] = np.nan
    all_frames = [train_fe, test_fe] + ([orig_fe] if orig_fe is not None else [])
    cat_cols = [c for c in feature_cols if any(str(f[c].dtype) in ("object", "string") for f in all_frames if c in f.columns)]
    for col in cat_cols:
        values = pd.concat([f[col].astype("string") for f in all_frames if col in f.columns])
        mode = values.mode().iloc[0] if len(values.mode()) else "__MISSING__"
        for f in all_frames:
            f[col] = f[col].astype("string").fillna(mode).astype(str)
    for col in [c for c in feature_cols if c not in cat_cols]:
        values = pd.concat([f[col] for f in all_frames if col in f.columns]).replace([np.inf, -np.inf], np.nan)
        fill = values.median()
        for f in all_frames:
            f[col] = f[col].replace([np.inf, -np.inf], np.nan).fillna(fill)
            if f[col].dtype == "float64":
                f[col] = f[col].astype(np.float32)
    X = train_fe[feature_cols].reset_index(drop=True)
    y = train_fe[target].astype(int).reset_index(drop=True)
    X_test = test_fe[feature_cols].reset_index(drop=True)
    X_orig = orig_fe[feature_cols].reset_index(drop=True) if orig_fe is not None else None
    y_orig = orig_fe[target].astype(int).reset_index(drop=True) if orig_fe is not None else None
    return X, y, X_test, X_orig, y_orig, cat_cols
