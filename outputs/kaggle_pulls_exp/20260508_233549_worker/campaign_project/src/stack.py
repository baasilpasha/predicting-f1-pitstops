from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def stack_predictions(run_dir: Path, y: pd.Series, test_ids: pd.Series, target: str, oofs: Dict[str, np.ndarray], tests: Dict[str, np.ndarray], n_splits: int = 5, seed: int = 42) -> dict:
    names = list(oofs)
    X = np.column_stack([oofs[n] for n in names])
    Xt = np.column_stack([tests[n] for n in names])
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(Xt))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        model = LogisticRegression(max_iter=1000)
        model.fit(X[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X[va])[:, 1]
        test_pred += model.predict_proba(Xt)[:, 1] / n_splits
    auc = float(roc_auc_score(y, oof))
    np.save(run_dir / "stack_oof.npy", oof)
    np.save(run_dir / "stack_test.npy", test_pred)
    sub_path = run_dir / "stack_submission.csv"
    pd.DataFrame({"id": test_ids.values, target: np.clip(test_pred, 0, 1)}).to_csv(sub_path, index=False)
    return {"auc": auc, "features": names, "oof_path": str(run_dir / "stack_oof.npy"), "test_path": str(run_dir / "stack_test.npy"), "submission_path": str(sub_path)}
