import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train_sequence_ensemble import DATA_DIR, ID_COL, OUT_DIR, TARGET


MODEL_NAMES = [
    "cat_public_recipe_with_original",
    "cat_v2_interactions_stats",
    "cat_depth8_lr035",
    "cat_depth9_lr028",
    "lgb_fast_64",
    "lgb_fast_96",
    "lgb_fast_128",
]


def load_available() -> tuple[pd.Series, pd.Series, dict[str, np.ndarray], dict[str, np.ndarray]]:
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=[TARGET])
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=[ID_COL])
    oofs = {}
    tests = {}
    for name in MODEL_NAMES:
        oof_path = OUT_DIR / f"oof_{name}.npy"
        test_path = OUT_DIR / f"test_{name}.npy"
        if oof_path.exists() and test_path.exists():
            oofs[name] = np.load(oof_path)
            tests[name] = np.load(test_path)
    return train[TARGET].astype(int), test[ID_COL], oofs, tests


def coordinate_blend(
    y: pd.Series,
    oofs: dict[str, np.ndarray],
    passes: int = 12,
    grid: Optional[np.ndarray] = None,
) -> tuple[dict[str, float], float]:
    if grid is None:
        grid = np.linspace(0.0, 1.0, 101)
    names = list(oofs)
    weights = {name: 1.0 / len(names) for name in names}
    best_pred = sum(weights[name] * oofs[name] for name in names)
    best_auc = roc_auc_score(y, best_pred)

    for _ in range(passes):
        improved = False
        for name in names:
            base_weight = weights[name]
            other_total = 1.0 - base_weight
            other_pred = best_pred - base_weight * oofs[name]
            if other_total > 0:
                other_pred = other_pred / other_total
            local_best_auc = best_auc
            local_best_weight = base_weight
            local_best_pred = best_pred
            for w in grid:
                pred = w * oofs[name] + (1.0 - w) * other_pred
                auc = roc_auc_score(y, pred)
                if auc > local_best_auc:
                    local_best_auc = auc
                    local_best_weight = float(w)
                    local_best_pred = pred
            if local_best_auc > best_auc + 1e-9:
                scale = (1.0 - local_best_weight) / max(1e-12, other_total)
                for other in names:
                    if other == name:
                        weights[other] = local_best_weight
                    else:
                        weights[other] *= scale
                best_auc = local_best_auc
                best_pred = local_best_pred
                improved = True
        if not improved:
            break
    return weights, best_auc


def main() -> None:
    y, test_id, oofs, tests = load_available()
    print("Loaded models:", list(oofs), flush=True)
    model_scores = {name: roc_auc_score(y, pred) for name, pred in oofs.items()}
    for name, auc in sorted(model_scores.items(), key=lambda kv: kv[1], reverse=True):
        print(f"{name}: {auc:.6f}", flush=True)

    weights, auc = coordinate_blend(y, oofs)
    print("Weights:", weights, flush=True)
    print(f"Blend OOF AUC: {auc:.6f}", flush=True)

    test_pred = sum(weights[name] * tests[name] for name in weights)
    sub_path = OUT_DIR / "submission_local_cv_best_blend.csv"
    pd.DataFrame({ID_COL: test_id, TARGET: test_pred.clip(0, 1)}).to_csv(sub_path, index=False)

    metrics = {
        "model_scores": {k: float(v) for k, v in model_scores.items()},
        "blend_auc": float(auc),
        "weights": {k: float(v) for k, v in weights.items()},
        "submission_file": str(sub_path),
    }
    metrics_path = OUT_DIR / "metrics_local_cv_best_blend.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {sub_path}", flush=True)
    print(f"Saved {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
