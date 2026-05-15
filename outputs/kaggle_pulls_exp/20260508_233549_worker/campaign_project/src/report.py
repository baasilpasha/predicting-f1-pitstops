from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    view = df.fillna("").astype(str)
    cols = list(view.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(row[c].replace("\n", " ") for c in cols) + " |")
    return "\n".join(lines)


def build_report(outputs_dir: str | Path, report_path: str | Path) -> Path:
    outputs_dir = Path(outputs_dir)
    registry = outputs_dir / "registry"
    exp = _read_csv(registry / "experiments.csv")
    blends = _read_csv(registry / "blends.csv")
    subs = _read_csv(registry / "submissions.csv")
    lines = ["# latest_report.md", "", "## Best Single Models"]
    if not exp.empty and "auc" in exp:
        view = exp.copy()
        view["auc"] = pd.to_numeric(view["auc"], errors="coerce")
        lines.append(_table(view.sort_values("auc", ascending=False).head(10)))
    else:
        lines.append("No registered experiments yet.")
    lines += ["", "## Best Blends"]
    if not blends.empty and "auc" in blends:
        view = blends.copy()
        view["auc"] = pd.to_numeric(view["auc"], errors="coerce")
        lines.append(_table(view.sort_values("auc", ascending=False).head(10)))
    else:
        lines.append("No registered blends yet.")
    lines += ["", "## Correlations"]
    pred_files = sorted(outputs_dir.glob("**/*oof*.npy"))
    rows = []
    arrays = []
    names = []
    for p in pred_files:
        try:
            arr = np.load(p)
        except Exception:
            continue
        if len(arrays) and len(arr) != len(arrays[0]):
            continue
        arrays.append(arr)
        names.append(str(p))
    if len(arrays) >= 2:
        mat = np.corrcoef(np.column_stack(arrays), rowvar=False)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                rows.append({"a": names[i], "b": names[j], "corr": mat[i, j]})
        lines.append(_table(pd.DataFrame(rows).sort_values("corr", ascending=False).head(20)))
    else:
        lines.append("Not enough comparable OOF files for correlations.")
    lines += ["", "## Suspicious Results"]
    suspicious = []
    if not exp.empty:
        for _, row in exp.iterrows():
            auc = pd.to_numeric(pd.Series([row.get("auc")]), errors="coerce").iloc[0]
            if pd.notna(auc) and auc > 0.99:
                suspicious.append(f"Very high AUC: {row.get('name')} {auc}")
    lines.append("\n".join(suspicious) if suspicious else "None flagged.")
    lines += ["", "## Submissions"]
    lines.append(_table(subs.tail(20)) if not subs.empty else "No registered submissions yet.")
    lines += ["", "## Next Recommended Experiments", "- Run CatBoost public_recipe seed variants on Kaggle GPU.", "- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.", "- Blend all registered OOF predictions after each worker pull.", "- Try stack only after at least 4 strong OOF sources exist."]
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    latest = outputs_dir / "latest_report.md"
    latest.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def best_registered_auc(outputs_dir: str | Path) -> Optional[float]:
    outputs_dir = Path(outputs_dir)
    registry = outputs_dir / "registry"
    values = []
    for filename in ["experiments.csv", "blends.csv"]:
        df = _read_csv(registry / filename)
        if not df.empty and "auc" in df:
            values.extend(pd.to_numeric(df["auc"], errors="coerce").dropna().tolist())
    return max(values) if values else None
