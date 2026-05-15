#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import features_combined, features_public_recipe, features_sequence
from src.blend import load_prediction_pool, write_blend
from src.config import load_config, write_json
from src.io import load_competition_data, load_original_data, save_predictions, unique_dir, zip_dir
from src.leakage import assert_no_leakage, audit_schema
from src.registry import ensure_registries, register_blend, register_experiment, register_submission
from src.report import build_report
from src.stack import stack_predictions


FEATURE_BUILDERS = {
    "public_recipe": features_public_recipe.build_features,
    "sequence_v2": features_sequence.build_features,
    "combined": features_combined.build_features,
}


def now() -> str:
    import time

    return time.strftime("%Y-%m-%d %H:%M:%S")


def registry_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["paths"].get("registry_dir", "outputs/registry"))


def outputs_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["paths"].get("outputs_dir", "outputs"))


def data_for_mode(cfg: Dict[str, Any], smoke: bool = False):
    if smoke:
        s = cfg.get("smoke", {})
        train, test, sample = load_competition_data(cfg, s.get("train_rows"), s.get("test_rows"))
        original = load_original_data(cfg, s.get("original_rows"))
    else:
        train, test, sample = load_competition_data(cfg)
        original = load_original_data(cfg) if cfg.get("training", {}).get("include_original", True) else None
    return train, test, sample, original


def cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    train, test, _, original = data_for_mode(cfg, smoke=False)
    target = cfg["project"]["target"]
    id_col = cfg["project"]["id_col"]
    report = audit_schema(train, test, target, id_col)
    if original is not None:
        assert_no_leakage(original)
        report["original_rows"] = len(original)
        report["original_columns"] = list(original.columns)
    expected_train = cfg.get("audit", {}).get("expected_train_rows")
    expected_test = cfg.get("audit", {}).get("expected_test_rows")
    if expected_train and len(train) != expected_train:
        report["issues"].append(f"unexpected train rows: {len(train)} != {expected_train}")
    if expected_test and len(test) != expected_test:
        report["issues"].append(f"unexpected test rows: {len(test)} != {expected_test}")
    report["ok"] = not report["issues"]
    out = outputs_dir(cfg) / "audit_report.json"
    write_json(out, report)
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["ok"] else 1


def build_feature_set(cfg: Dict[str, Any], feature_set: str, smoke: bool):
    train, test, _, original = data_for_mode(cfg, smoke=smoke)
    target = cfg["project"]["target"]
    id_col = cfg["project"]["id_col"]
    assert_no_leakage(train, test)
    if original is not None:
        assert_no_leakage(original)
    return FEATURE_BUILDERS[feature_set](train, test, original, target, id_col), test[id_col]


def run_experiment(cfg: Dict[str, Any], exp: Dict[str, Any], smoke: bool = False) -> Dict[str, Any]:
    from src import models_catboost, models_lgbm, models_xgb

    target = cfg["project"]["target"]
    model_name = exp["model"]
    feature_set = exp["feature_set"]
    run_name = ("smoke_" if smoke else "") + exp["name"]
    run_dir = unique_dir(outputs_dir(cfg) / "runs", run_name)
    (X, y, X_test, X_orig, y_orig, cat_cols), test_ids = build_feature_set(cfg, feature_set, smoke=smoke)
    params = dict(exp.get("params", {}))
    n_splits = cfg.get("validation", {}).get("n_splits", 3)
    if smoke:
        n_splits = cfg.get("smoke", {}).get("n_splits", 2)
        iterations = cfg.get("smoke", {}).get("iterations", {})
        if model_name == "catboost":
            params["iterations"] = iterations.get("catboost", 30)
            params["verbose"] = False
            params["od_wait"] = 10
        elif model_name == "lightgbm":
            params["n_estimators"] = iterations.get("lightgbm", 30)
        elif model_name == "xgboost":
            params["n_estimators"] = iterations.get("xgboost", 30)
    seed = int(exp.get("seed", cfg["project"].get("seed", 42)))
    use_gpu = bool(cfg.get("training", {}).get("use_gpu", False)) and not smoke
    runners = {"catboost": models_catboost.run_cv, "lightgbm": models_lgbm.run_cv, "xgboost": models_xgb.run_cv}
    if model_name not in runners:
        raise ValueError(f"Unknown model: {model_name}")
    oof, test_pred, auc, fold_scores = runners[model_name](X, y, X_test, X_orig, y_orig, cat_cols, params, seed, n_splits, use_gpu)
    paths = save_predictions(run_dir, oof, test_pred, test_ids, target)
    metrics = {"name": run_name, "model": model_name, "feature_set": feature_set, "auc": auc, "fold_scores": fold_scores, "params": params, "rows": {"train": len(X), "test": len(X_test), "original": 0 if X_orig is None else len(X_orig)}}
    write_json(run_dir / "metrics.json", metrics)
    if cfg.get("training", {}).get("save_feature_list", True):
        (run_dir / "features.txt").write_text("\n".join(map(str, X.columns)), encoding="utf-8")
    register_experiment(registry_dir(cfg), {"time": now(), "name": run_name, "model": model_name, "feature_set": feature_set, "auc": auc, "run_dir": str(run_dir), **paths, "notes": "smoke" if smoke else ""})
    print(json.dumps(metrics, indent=2, default=str))
    return {**metrics, **paths, "run_dir": str(run_dir)}


def cmd_smoke(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    smoke_exps = [e for e in cfg.get("experiments", []) if e.get("enabled", True)]
    smoke_exps = smoke_exps[: args.limit]
    results = []
    for exp in smoke_exps:
        results.append(run_experiment(cfg, exp, smoke=True))
    print(f"Smoke complete: {len(results)} experiments")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    exps = [e for e in cfg.get("experiments", []) if e.get("enabled", True)]
    if args.name:
        exps = [e for e in exps if e["name"] == args.name]
    if not exps:
        raise SystemExit("No experiments selected")
    for exp in exps:
        run_experiment(cfg, exp, smoke=False)
    return 0


def cmd_blend(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    train, test, _, _ = data_for_mode(cfg, smoke=False)
    target = cfg["project"]["target"]
    oofs, tests = load_prediction_pool(outputs_dir(cfg), train[target].astype(int))
    run_dir = unique_dir(outputs_dir(cfg) / "blends", "coordinate")
    meta = write_blend(run_dir, train[target].astype(int), test[cfg["project"]["id_col"]], target, oofs, tests)
    register_blend(registry_dir(cfg), {"time": now(), "name": run_dir.name, "auc": meta["auc"], "weights": json.dumps(meta["weights"]), "run_dir": str(run_dir), "oof_path": meta["oof_path"], "test_path": meta["test_path"], "submission_path": meta["submission_path"]})
    print(json.dumps(meta, indent=2))
    return 0


def cmd_stack(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    train, test, _, _ = data_for_mode(cfg, smoke=False)
    target = cfg["project"]["target"]
    oofs, tests = load_prediction_pool(outputs_dir(cfg), train[target].astype(int))
    oofs = {k: v for k, v in oofs.items() if "blend" not in k and "stack" not in k}
    tests = {k: v for k, v in tests.items() if k in oofs}
    run_dir = unique_dir(outputs_dir(cfg) / "stacks", "logistic")
    meta = stack_predictions(run_dir, train[target].astype(int), test[cfg["project"]["id_col"]], target, oofs, tests, cfg.get("stack", {}).get("n_splits", 5), cfg["project"].get("seed", 42))
    register_blend(registry_dir(cfg), {"time": now(), "name": run_dir.name, "auc": meta["auc"], "weights": "stack_logistic", "run_dir": str(run_dir), "oof_path": meta["oof_path"], "test_path": meta["test_path"], "submission_path": meta["submission_path"], "notes": "stack"})
    print(json.dumps(meta, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    path = build_report(outputs_dir(cfg), outputs_dir(cfg) / "reports" / "latest_report.md")
    print(f"Wrote {path} and {outputs_dir(cfg) / 'latest_report.md'}")
    return 0


def cmd_package_kaggle(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    worker = Path("kaggle_worker")
    (worker / "src").mkdir(parents=True, exist_ok=True)
    for path in Path("src").glob("*.py"):
        shutil.copy2(path, worker / "src" / path.name)
    shutil.copy2(args.config, worker / "campaign_config.yaml")
    shutil.copy2("campaign.py", worker / "campaign.py")
    if not (worker / "run_campaign.py").exists():
        raise FileNotFoundError("kaggle_worker/run_campaign.py missing")
    import time

    package_dir = outputs_dir(cfg) / "packages"
    package_dir.mkdir(parents=True, exist_ok=True)
    staging = package_dir / f"staging_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.copytree(worker, staging, ignore=shutil.ignore_patterns("*.zip", "__pycache__"))
    package = zip_dir(staging, package_dir / f"worker_package_{time.strftime('%Y%m%d_%H%M%S')}.zip")
    print(f"Packaged {package}")
    return 0


def cmd_submit_register(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    if args.confirm != "YES_SUBMIT":
        raise SystemExit("Refusing to register/submit without --confirm YES_SUBMIT")
    register_submission(registry_dir(cfg), {"time": now(), "name": args.name, "source": args.source, "auc": args.auc or "", "submission_path": args.source, "confirmed": True, "notes": "human confirmed"})
    print("Registered confirmed submission candidate.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="campaign_config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--limit", type=int, default=2)
    run = sub.add_parser("run")
    run.add_argument("--name")
    sub.add_parser("blend")
    sub.add_parser("stack")
    sub.add_parser("report")
    sub.add_parser("package-kaggle")
    reg = sub.add_parser("register-submission")
    reg.add_argument("--name", required=True)
    reg.add_argument("--source", required=True)
    reg.add_argument("--auc")
    reg.add_argument("--confirm", required=True)
    args = parser.parse_args(argv)
    return {
        "audit": cmd_audit,
        "smoke": cmd_smoke,
        "run": cmd_run,
        "blend": cmd_blend,
        "stack": cmd_stack,
        "report": cmd_report,
        "package-kaggle": cmd_package_kaggle,
        "register-submission": cmd_submit_register,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
