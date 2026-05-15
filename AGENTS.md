# F1 Pit Stop Experiment Factory Rules

This repository is an experiment factory for Kaggle Playground Series S6E5: Predicting F1 Pit Stops.

## Objective

- Optimize local out-of-fold ROC-AUC first.
- Save a Kaggle-format `id,PitNextLap` submission only from registered predictions.
- Local Mac runs are for audit, smoke tests, blending, packaging, and small slices only.
- Long model training belongs on Kaggle GPU workers.

## Non-Negotiable Experiment Rules

- Never overwrite outputs. Every experiment, blend, stack, report, and package must write to a unique timestamped directory.
- Every model experiment must save:
  - OOF predictions for train rows.
  - Test predictions for test rows.
  - A metrics JSON.
  - A row in `outputs/registry/experiments.csv`.
- Every blend must save predictions and register in `outputs/registry/blends.csv`.
- Every submission candidate must register in `outputs/registry/submissions.csv`.
- `Normalized_TyreLife` is forbidden. Always drop it from original/external data. Any feature matrix containing it must fail audit.
- Leakage audit must pass before training, blending, stacking, or packaging.
- Do not promote a model/blend unless its local OOF ROC-AUC improves the relevant previous candidate.
- Suspiciously high CV, missing OOF rows, duplicate IDs, bad submission row counts, or unavailable test predictions must be flagged in reports.
- Kaggle submission requires explicit human confirmation. Scripts must refuse to submit unless confirmation is passed.

## Initial Campaign Batches

1. CatBoost `public_recipe` seed ensemble.
2. CatBoost `sequence_v2` seed ensemble.
3. CatBoost `combined` feature set.
4. LightGBM/XGBoost diverse model batch.
5. Blend/stack all saved predictions.

## Local Workflow

1. `python3 campaign.py audit`
2. `python3 campaign.py smoke`
3. `python3 campaign.py package-kaggle`
4. Push/run worker with scripts in `scripts/`.
5. Pull outputs, unpack, then run `blend`, `stack`, and `report`.

## Kaggle Worker Rules

- Worker runs must zip all outputs to `artifacts.zip`.
- Worker code must be self-contained under `kaggle_worker/`.
- Worker may use GPU for CatBoost/XGBoost when configured.
- Worker must still save OOF/test predictions and registry files.

## Automation Loop Rules

- `campaign.py auto --dry-run` is the required preflight before a real automation run.
- The automation loop may push kernels, poll status, pull artifacts, ingest registries, blend, stack, and report.
- The automation loop stops when `automation.target_auc` is met, patience is exhausted, max rounds is reached, or Kaggle fails.
- The automation loop must never submit to Kaggle. Submission remains `scripts/submit_candidate.sh ... YES_SUBMIT`.
