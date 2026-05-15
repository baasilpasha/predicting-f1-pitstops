from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def load_prediction_pool(outputs_dir: str | Path, y: pd.Series) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    outputs_dir = Path(outputs_dir)
    oofs: Dict[str, np.ndarray] = {}
    tests: Dict[str, np.ndarray] = {}
    for oof_path in sorted(outputs_dir.glob("**/*oof*.npy")):
        if "registry" in oof_path.parts:
            continue
        arr = np.load(oof_path)
        if len(arr) != len(y):
            continue
        test_candidates = [
            Path(str(oof_path).replace("oof", "test", 1)),
            oof_path.with_name(oof_path.name.replace("oof", "test", 1)),
        ]
        test_path = next((p for p in test_candidates if p.exists()), None)
        if test_path is None:
            continue
        name = oof_path.parent.name + "/" + oof_path.stem
        oofs[name] = arr
        tests[name] = np.load(test_path)
    return oofs, tests


def coordinate_blend(y: pd.Series, oofs: Dict[str, np.ndarray], passes: int = 8) -> Tuple[Dict[str, float], np.ndarray, float]:
    names = list(oofs)
    if not names:
        raise ValueError("No OOF predictions found for blending")
    weights = {n: 1.0 / len(names) for n in names}
    pred = sum(weights[n] * oofs[n] for n in names)
    best = roc_auc_score(y, pred)
    grid = np.linspace(0, 1, 101)
    for _ in range(passes):
        improved = False
        for name in names:
            old = weights[name]
            other_total = 1 - old
            other = pred - old * oofs[name]
            if other_total > 0:
                other = other / other_total
            local_best, local_w, local_pred = best, old, pred
            for w in grid:
                cand = w * oofs[name] + (1 - w) * other
                auc = roc_auc_score(y, cand)
                if auc > local_best:
                    local_best, local_w, local_pred = auc, float(w), cand
            if local_best > best + 1e-10:
                scale = (1 - local_w) / max(other_total, 1e-12)
                for n in names:
                    weights[n] = local_w if n == name else weights[n] * scale
                best, pred, improved = local_best, local_pred, True
        if not improved:
            break
    return weights, pred, float(best)


def select_blend_candidates(
    y: pd.Series,
    oofs: Dict[str, np.ndarray],
    tests: Dict[str, np.ndarray],
    max_candidates: int = 36,
    duplicate_corr: float = 0.999999,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    scored = []
    for name, pred in oofs.items():
        if name not in tests:
            continue
        scored.append((roc_auc_score(y, pred), name, pred))
    scored.sort(reverse=True, key=lambda x: x[0])

    selected: Dict[str, np.ndarray] = {}
    selected_tests: Dict[str, np.ndarray] = {}
    selected_preds: list[np.ndarray] = []
    for _, name, pred in scored:
        if len(selected) >= max_candidates:
            break
        is_duplicate = False
        for prev in selected_preds:
            corr = np.corrcoef(pred, prev)[0, 1]
            if np.isfinite(corr) and corr >= duplicate_corr:
                is_duplicate = True
                break
        if is_duplicate:
            continue
        selected[name] = pred
        selected_tests[name] = tests[name]
        selected_preds.append(pred)
    return selected, selected_tests


def write_blend(run_dir: Path, y: pd.Series, test_ids: pd.Series, target: str, oofs: Dict[str, np.ndarray], tests: Dict[str, np.ndarray]) -> dict:
    oofs, tests = select_blend_candidates(y, oofs, tests)
    weights, oof_pred, auc = coordinate_blend(y, oofs)
    test_pred = sum(weights[n] * tests[n] for n in weights)
    np.save(run_dir / "blend_oof.npy", oof_pred)
    np.save(run_dir / "blend_test.npy", test_pred)
    sub_path = run_dir / "blend_submission.csv"
    pd.DataFrame({"id": test_ids.values, target: np.clip(test_pred, 0, 1)}).to_csv(sub_path, index=False)
    meta = {"auc": auc, "weights": weights, "submission_path": str(sub_path), "oof_path": str(run_dir / "blend_oof.npy"), "test_path": str(run_dir / "blend_test.npy")}
    (run_dir / "blend_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
