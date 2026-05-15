from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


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
    df["EstimatedRaceLaps"] = df["LapNumber"] / (df["RaceProgress"] + eps)
    df["RemainingRaceLaps"] = df["EstimatedRaceLaps"] - df["LapNumber"]
    return df


def add_counts(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    df = df.copy()
    for cols in [["Driver"], ["Race"], ["Compound"], ["Year", "Race"], ["Year", "Race", "Driver"], ["Year", "Race", "Driver", "Stint"], ["Race", "Compound"], ["Driver", "Compound"]]:
        df["cnt_" + "_".join(cols)] = df.groupby(cols, observed=True)[id_col].transform("count")
    return df


def add_sequence_features(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    df = df.copy()
    for c in ["Driver", "Race", "Compound"]:
        df[c] = df[c].astype("category")
    df["_CompoundCode"] = df["Compound"].cat.codes.astype("int16")
    specs = [("yr_race_driver", ["Year", "Race", "Driver"]), ("yr_race_driver_stint", ["Year", "Race", "Driver", "Stint"])]
    shift_cols = ["PitStop", "LapNumber", "Stint", "TyreLife", "Position", "LapTime (s)", "LapTime_Delta", "Cumulative_Degradation", "RaceProgress", "Position_Change", "_CompoundCode"]
    blocks = []
    for prefix, keys in specs:
        ordered = df.sort_values(keys + ["LapNumber", id_col])
        grouped = ordered.groupby(keys, observed=True, sort=False)
        block = pd.DataFrame(index=ordered.index)
        for col in shift_cols:
            block[f"{prefix}_prev_{col}"] = grouped[col].shift(1)
            block[f"{prefix}_next_{col}"] = grouped[col].shift(-1)
        block[f"{prefix}_prev_lap_gap"] = ordered["LapNumber"] - block[f"{prefix}_prev_LapNumber"]
        block[f"{prefix}_next_lap_gap"] = block[f"{prefix}_next_LapNumber"] - ordered["LapNumber"]
        block[f"{prefix}_prev_is_adjacent"] = (block[f"{prefix}_prev_lap_gap"] == 1).astype("int8")
        block[f"{prefix}_next_is_adjacent"] = (block[f"{prefix}_next_lap_gap"] == 1).astype("int8")
        block[f"{prefix}_next_pit_adjacent"] = np.where(block[f"{prefix}_next_is_adjacent"].eq(1), block[f"{prefix}_next_PitStop"], -1)
        block[f"{prefix}_laps_to_next_pit"] = ordered["LapNumber"].where(ordered["PitStop"].eq(1)).groupby([ordered[k] for k in keys], observed=True, sort=False).bfill() - ordered["LapNumber"]
        blocks.append(block.sort_index())
    df = df.drop(columns=["_CompoundCode"])
    return pd.concat([df] + blocks, axis=1).copy()


def build_features(train: pd.DataFrame, test: pd.DataFrame, original: Optional[pd.DataFrame], target: str, id_col: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, Optional[pd.DataFrame], Optional[pd.Series], list[str]]:
    train = train.copy()
    test = test.copy()
    train["_part"] = "train"
    test["_part"] = "test"
    frames = [train.drop(columns=[target]), test]
    if original is not None and target in original.columns:
        orig = original.copy()
        orig[id_col] = -np.arange(1, len(orig) + 1)
        orig["_part"] = "original"
        frames.append(orig.drop(columns=[target]))
    all_df = pd.concat(frames, ignore_index=True)
    all_df = add_sequence_features(add_counts(add_row_features(all_df), id_col), id_col)
    feature_cols = [c for c in all_df.columns if c not in [id_col, "_part"]]
    cat_cols = [c for c in feature_cols if str(all_df[c].dtype) in ("object", "category")]
    for col in cat_cols:
        all_df[col] = all_df[col].astype("string").fillna("__MISSING__").astype(str)
    for col in [c for c in feature_cols if c not in cat_cols]:
        all_df[col] = all_df[col].replace([np.inf, -np.inf], np.nan).fillna(all_df[col].median())
        if all_df[col].dtype == "float64":
            all_df[col] = all_df[col].astype(np.float32)
    X = all_df.loc[all_df["_part"].eq("train"), feature_cols].reset_index(drop=True)
    X_test = all_df.loc[all_df["_part"].eq("test"), feature_cols].reset_index(drop=True)
    X_orig = all_df.loc[all_df["_part"].eq("original"), feature_cols].reset_index(drop=True) if (original is not None and target in original.columns) else None
    y_orig = original[target].astype(int).reset_index(drop=True) if X_orig is not None else None
    return X, train[target].astype(int).reset_index(drop=True), X_test, X_orig, y_orig, cat_cols
