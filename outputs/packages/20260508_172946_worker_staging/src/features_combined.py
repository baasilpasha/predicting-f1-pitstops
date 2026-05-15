from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd

from . import features_public_recipe, features_sequence


def build_features(train: pd.DataFrame, test: pd.DataFrame, original: Optional[pd.DataFrame], target: str, id_col: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, Optional[pd.DataFrame], Optional[pd.Series], list[str]]:
    Xp, y, Xpt, Xpo, y_orig, cat_cols = features_public_recipe.build_features(train, test, original, target, id_col)
    Xs, _, Xst, Xso, _, seq_cat = features_sequence.build_features(train, test, original, target, id_col)
    seq_keep = [c for c in Xs.columns if c not in Xp.columns and c not in seq_cat]
    X = pd.concat([Xp.reset_index(drop=True), Xs[seq_keep].add_prefix("seq_").reset_index(drop=True)], axis=1)
    X_test = pd.concat([Xpt.reset_index(drop=True), Xst[seq_keep].add_prefix("seq_").reset_index(drop=True)], axis=1)
    X_orig = None
    if Xpo is not None and Xso is not None:
        X_orig = pd.concat([Xpo.reset_index(drop=True), Xso[seq_keep].add_prefix("seq_").reset_index(drop=True)], axis=1)
    return X, y, X_test, X_orig, y_orig, cat_cols
