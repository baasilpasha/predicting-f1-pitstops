# Predicting F1 Pit Stops

A Kaggle experiment factory for Playground Series S6E5: Predicting F1 Pit Stops.

This repository is built as a reproducible model development pipeline with:
- structured experiments for CatBoost, LightGBM, and XGBoost
- registered OOF/test predictions and metrics
- automated audit and leakage checks
- Kaggle worker packaging for reproducible remote runs
- blending and stacking workflows

> The main project report is available at `f1_pitstop_report.ipynb` in the repository root.

## Why this project

This project demonstrates end-to-end competition workflow skills:
- data preparation and feature engineering
- model validation with out-of-fold predictions
- reproducible experiment tracking
- careful leakage auditing
- packaging and submission readiness for Kaggle

## Repository structure

- `f1_pitstop_report.ipynb` — primary project report for recruiters and reviewers
- `README.md` — this overview and usage guide
- `workflows/` — Python runner scripts and campaign configuration
- `src/` — shared feature, model, I/O, registry, and reporting modules
- `scripts/` — shell utilities for Kaggle worker and deployment
- `data/` — local dataset storage (not tracked in git)
- `outputs/` — generated experiment outputs and artifacts (ignored)
- `kaggle_worker/` — self-contained worker code for remote execution
- `kaggle_worker_exp/` — alternative worker experiment packaging

## Quick start

1. Clone the repository.
2. Install dependencies in a Python environment.
3. Place Kaggle data under `data/playground-series-s6e5/`.
4. Run the audit and smoke tests before training.

Example:

```bash
python3 workflows/campaign.py audit --config workflows/campaign_config.yaml
python3 workflows/campaign.py smoke --config workflows/campaign_config.yaml
```

## Key files

- `workflows/campaign.py` — main experiment runner and registry manager
- `src/` — reusable modeling and validation utilities
- `outputs/` — experiment results, predictions, and metrics (not committed)
- `f1_pitstop_report.ipynb` — readable project notebook summary

## Note for reviewers

The repository is intentionally structured so the main report is visible at the top level. All generated outputs are excluded from version control to keep the repository lightweight and focused on the workflow.
