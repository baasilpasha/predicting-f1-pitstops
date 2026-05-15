#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import features_combined, features_public_recipe, features_sequence
from src.blend import load_prediction_pool, write_blend
from src.config import load_config, write_json
from src.gpu import gpu_report, require_or_fallback_gpu
from src.io import load_competition_data, load_original_data, save_predictions, timestamp, unique_dir, zip_dir
from src.leakage import assert_no_leakage, audit_schema
from src.registry import ensure_registries, register_blend, register_experiment, register_submission
from src.report import best_registered_auc, build_report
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
    report["accelerator"] = gpu_report()
    if cfg.get("training", {}).get("require_gpu", False) and not report["accelerator"].get("gpu_available", False):
        report["issues"].append("GPU is required by config but no usable NVIDIA GPU is visible")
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
    write_json(
        run_dir / "run_config.json",
        {
            "experiment": exp,
            "project": cfg.get("project", {}),
            "training": cfg.get("training", {}),
            "validation": cfg.get("validation", {}),
            "smoke": smoke,
            "config_path": cfg.get("_config_path", ""),
        },
    )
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
    use_gpu = require_or_fallback_gpu(cfg) and not smoke
    runners = {"catboost": models_catboost.run_cv, "lightgbm": models_lgbm.run_cv, "xgboost": models_xgb.run_cv}
    if model_name not in runners:
        raise ValueError(f"Unknown model: {model_name}")
    if cfg.get("training", {}).get("save_feature_list", True):
        (run_dir / "features.txt").write_text("\n".join(map(str, X.columns)), encoding="utf-8")
    write_json(
        run_dir / "start_metrics.json",
        {
            "name": run_name,
            "model": model_name,
            "feature_set": feature_set,
            "params": params,
            "seed": seed,
            "n_splits": n_splits,
            "use_gpu": use_gpu,
            "rows": {"train": len(X), "test": len(X_test), "original": 0 if X_orig is None else len(X_orig)},
        },
    )
    oof, test_pred, auc, fold_scores = runners[model_name](
        X,
        y,
        X_test,
        X_orig,
        y_orig,
        cat_cols,
        params,
        seed,
        n_splits,
        use_gpu,
        checkpoint_dir=run_dir,
    )
    paths = save_predictions(run_dir, oof, test_pred, test_ids, target)
    metrics = {"name": run_name, "model": model_name, "feature_set": feature_set, "auc": auc, "fold_scores": fold_scores, "params": params, "rows": {"train": len(X), "test": len(X_test), "original": 0 if X_orig is None else len(X_orig)}}
    write_json(run_dir / "metrics.json", metrics)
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
    failures = []
    for exp in exps:
        try:
            run_experiment(cfg, exp, smoke=False)
        except Exception as exc:
            failures.append((exp.get("name", "unknown"), str(exc)))
            fail_dir = unique_dir(outputs_dir(cfg) / "runs", f"FAILED_{exp.get('name', 'unknown')}")
            write_json(fail_dir / "failure.json", {"experiment": exp, "error": str(exc)})
            register_experiment(
                registry_dir(cfg),
                {
                    "time": now(),
                    "name": exp.get("name", "unknown"),
                    "model": exp.get("model", ""),
                    "feature_set": exp.get("feature_set", ""),
                    "auc": "",
                    "run_dir": str(fail_dir),
                    "notes": f"FAILED: {exc}",
                },
            )
            print(f"Experiment failed but campaign continues: {exp.get('name')} -> {exc}", flush=True)
            if not args.keep_going:
                raise
    if failures:
        print(f"Completed with {len(failures)} failed experiments.", flush=True)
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


def _append_registry_file(local_path: Path, incoming_path: Path) -> None:
    if not incoming_path.exists():
        return
    local_path.parent.mkdir(parents=True, exist_ok=True)
    incoming = pd.read_csv(incoming_path)
    if incoming.empty:
        return
    if local_path.exists():
        local = pd.read_csv(local_path)
        combined = pd.concat([local, incoming], ignore_index=True)
        combined = combined.drop_duplicates()
    else:
        combined = incoming
    combined.to_csv(local_path, index=False)


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    artifact = Path(args.artifact)
    if not artifact.exists():
        raise FileNotFoundError(artifact)
    ingest_root = Path(cfg.get("automation", {}).get("ingest_root", outputs_dir(cfg) / "kaggle_ingested"))
    run_dir = unique_dir(ingest_root, "artifact")
    if artifact.suffix == ".zip":
        with zipfile.ZipFile(artifact) as zf:
            zf.extractall(run_dir)
    else:
        shutil.copytree(artifact, run_dir / artifact.name)
    incoming_outputs = run_dir / "outputs"
    if not incoming_outputs.exists():
        incoming_outputs = run_dir
    for filename in ["experiments.csv", "blends.csv", "submissions.csv"]:
        _append_registry_file(registry_dir(cfg) / filename, incoming_outputs / "registry" / filename)
    print(f"Ingested {artifact} into {run_dir}")
    return 0


def _write_kaggle_bootstrap(worker: Path) -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(worker / "campaign.py", "campaign.py")
        zf.write(worker / "campaign_config.yaml", "campaign_config.yaml")
        for path in sorted((worker / "src").glob("*.py")):
            zf.write(path, f"src/{path.name}")
    encoded = base64.b64encode(payload.getvalue()).decode("ascii")
    bootstrap = f'''from __future__ import annotations

import base64
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


PAYLOAD_B64 = {encoded!r}


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def probe_gpu() -> None:
    import json
    import subprocess as sp
    result = {{}}
    try:
        out = sp.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                      check=True, text=True, capture_output=True, timeout=15)
        lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
        result["nvidia_smi"] = lines
        result["gpu_found"] = bool(lines)
    except Exception as e:
        result["nvidia_smi_error"] = str(e)
        result["gpu_found"] = False
    try:
        import torch
        result["torch_cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            result["torch_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        result["torch_cuda"] = False
    result["gpu_available"] = result.get("gpu_found", False) or result.get("torch_cuda", False)
    print("=== GPU PROBE ===", flush=True)
    print(json.dumps(result, indent=2), flush=True)
    if result["gpu_available"]:
        print("GPU AVAILABLE: YES - will use GPU acceleration", flush=True)
    else:
        print("GPU AVAILABLE: NO - falling back to CPU (training will be slower)", flush=True)
    print("=================", flush=True)


def main() -> None:
    work = Path.cwd()
    probe_gpu()
    project = work / "campaign_project"
    if project.exists():
        raise FileExistsError(project)
    project.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD_B64))) as zf:
        zf.extractall(project)

    campaign = project / "campaign.py"
    cfg = project / "campaign_config.yaml"
    run([sys.executable, str(campaign), "--config", str(cfg), "audit"], cwd=work)
    run([sys.executable, str(campaign), "--config", str(cfg), "run"], cwd=work)
    run([sys.executable, str(campaign), "--config", str(cfg), "blend"], cwd=work)
    run([sys.executable, str(campaign), "--config", str(cfg), "stack"], cwd=work)
    run([sys.executable, str(campaign), "--config", str(cfg), "report"], cwd=work)

    out = work / "outputs"
    artifact = work / "artifacts.zip"
    if artifact.exists():
        raise FileExistsError(artifact)
    shutil.make_archive(str(artifact.with_suffix("")), "zip", out)
    print(f"Wrote {{artifact}}", flush=True)


if __name__ == "__main__":
    main()
'''
    (worker / "run_campaign.py").write_text(bootstrap)


def cmd_package_kaggle(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    worker = Path(getattr(args, "worker_dir", "kaggle_worker"))
    (worker / "src").mkdir(parents=True, exist_ok=True)
    for path in Path("src").glob("*.py"):
        shutil.copy2(path, worker / "src" / path.name)
    shutil.copy2("campaign.py", worker / "campaign.py")
    if not (worker / "run_campaign.py").exists():
        raise FileNotFoundError(f"{worker}/run_campaign.py missing")
    if not (worker / "campaign_config.yaml").exists():
        raise FileNotFoundError(f"{worker}/campaign_config.yaml missing")
    _write_kaggle_bootstrap(worker)

    package_dir = outputs_dir(cfg) / "packages"
    package_dir.mkdir(parents=True, exist_ok=True)
    staging = package_dir / f"{timestamp()}_worker_staging"
    suffix = 1
    while staging.exists():
        staging = package_dir / f"{timestamp()}_worker_staging_{suffix}"
        suffix += 1
    shutil.copytree(worker, staging, ignore=shutil.ignore_patterns("*.zip", "__pycache__"))
    package = zip_dir(staging, package_dir / f"worker_package_{staging.name}.zip")
    print(f"Packaged {package}")
    return 0


def cmd_auto(args: argparse.Namespace) -> int:
    from src.kaggle_api import kernel_id, pull_kernel_outputs, push_kernel, wait_for_kernel

    cfg = load_config(args.config)
    ensure_registries(registry_dir(cfg))
    auto = cfg.get("automation", {})
    target_auc = float(args.target_auc or auto.get("target_auc", 0.96))
    max_rounds = int(args.max_rounds or auto.get("max_rounds", 10))
    patience = int(args.patience or auto.get("patience_rounds", 3))
    poll_seconds = int(args.poll_seconds or auto.get("poll_seconds", 300))
    if auto.get("auto_submit", False):
        raise SystemExit("auto_submit must remain false. Human confirmation is required for submissions.")

    print("Automation preflight: audit -> package -> optional smoke", flush=True)
    cmd_audit(args)
    if auto.get("require_smoke_before_push", True) and not args.skip_smoke:
        smoke_args = argparse.Namespace(config=args.config, limit=args.smoke_limit)
        cmd_smoke(smoke_args)
    cmd_package_kaggle(args)
    before = best_registered_auc(outputs_dir(cfg)) or -1.0
    print(f"Current best registered AUC: {before:.6f}", flush=True)
    if before >= target_auc:
        cmd_report(args)
        print(f"Target already met: {before:.6f} >= {target_auc:.6f}", flush=True)
        return 0
    if args.dry_run:
        print("Dry run complete. No Kaggle kernel was pushed.", flush=True)
        return 0

    no_improve = 0
    best_auc = before
    for round_idx in range(1, max_rounds + 1):
        print(f"=== Automation round {round_idx}/{max_rounds} ===", flush=True)
        cmd_package_kaggle(args)
        kid = push_kernel(cfg)
        status = wait_for_kernel(cfg, kid, poll_seconds=poll_seconds)
        if status not in {"complete", "completed", "success", "succeeded"}:
            raise SystemExit(f"Kaggle kernel ended with status: {status}")
        pull_root = Path(auto.get("pull_root", outputs_dir(cfg) / "kaggle_pulls"))
        pull_dir = unique_dir(pull_root, f"round_{round_idx}")
        pull_kernel_outputs(cfg, pull_dir, kid)
        artifact = pull_dir / "artifacts.zip"
        if artifact.exists():
            ingest_args = argparse.Namespace(config=args.config, artifact=str(artifact))
            cmd_ingest(ingest_args)
        else:
            print(f"No artifacts.zip found in {pull_dir}; continuing with pulled files.", flush=True)
        cmd_blend(args)
        cmd_stack(args)
        cmd_report(args)
        current = best_registered_auc(outputs_dir(cfg)) or -1.0
        print(f"Best registered AUC after round {round_idx}: {current:.6f}", flush=True)
        if current >= target_auc:
            print(f"Target reached: {current:.6f} >= {target_auc:.6f}. Stopping.", flush=True)
            return 0
        if current > best_auc + 1e-9:
            best_auc = current
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Stopping after {no_improve} no-improvement rounds.", flush=True)
                return 0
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
    run.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    sub.add_parser("blend")
    sub.add_parser("stack")
    sub.add_parser("report")
    ingest = sub.add_parser("ingest")
    ingest.add_argument("--artifact", required=True)
    package = sub.add_parser("package-kaggle")
    package.add_argument("--worker-dir", default="kaggle_worker")
    auto = sub.add_parser("auto")
    auto.add_argument("--dry-run", action="store_true")
    auto.add_argument("--skip-smoke", action="store_true")
    auto.add_argument("--smoke-limit", type=int, default=2)
    auto.add_argument("--target-auc", type=float)
    auto.add_argument("--max-rounds", type=int)
    auto.add_argument("--patience", type=int)
    auto.add_argument("--poll-seconds", type=int)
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
        "ingest": cmd_ingest,
        "package-kaggle": cmd_package_kaggle,
        "auto": cmd_auto,
        "register-submission": cmd_submit_register,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
