# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 18:32:38 | exp_xgb_public_depth8_seed1234 | xgboost | public_recipe | 0.9517249184767724 | outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234/oof.npy | outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234/test.npy | outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234/submission.csv | outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234 |  |
| 2026-05-08 18:29:50 | exp_xgb_public_baseline_seed909 | xgboost | public_recipe | 0.9516425321795158 | outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909/oof.npy | outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909/test.npy | outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909/submission.csv | outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909 |  |
| 2026-05-08 18:35:27 | exp_xgb_combined_depth6_seed2026 | xgboost | combined | 0.950248837157728 | outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026/oof.npy | outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026/test.npy | outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026/submission.csv | outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026 |  |
| 2026-05-08 18:36:41 | exp_lgbm_public_gpu_maxbin63_seed1618 | lightgbm | public_recipe |  |  |  |  | outputs/runs/20260508_183641_FAILED_exp_lgbm_public_gpu_maxbin63_seed1618 | FAILED: bin size 10624 cannot run on GPU |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 18:38:29 | 20260508_183648_coordinate | 0.9521183820573432 | {"20260508_182700_exp_xgb_public_baseline_seed909/oof": 0.45, "20260508_182950_exp_xgb_public_depth8_seed1234/oof": 0.5062856238125396, "20260508_183239_exp_xgb_combined_depth6_seed2026/oof": 0.04371437618746042} | outputs/blends/20260508_183648_coordinate/blend_oof.npy | outputs/blends/20260508_183648_coordinate/blend_test.npy | outputs/blends/20260508_183648_coordinate/blend_submission.csv | outputs/blends/20260508_183648_coordinate |  |
| 2026-05-08 18:38:35 | 20260508_183832_logistic | 0.9519113468232582 | stack_logistic | outputs/stacks/20260508_183832_logistic/stack_oof.npy | outputs/stacks/20260508_183832_logistic/stack_test.npy | outputs/stacks/20260508_183832_logistic/stack_submission.csv | outputs/stacks/20260508_183832_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/blends/20260508_183648_coordinate/blend_oof.npy | outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234/oof.npy | 0.9984373689401966 |
| outputs/blends/20260508_183648_coordinate/blend_oof.npy | outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909/oof.npy | 0.9980976964947825 |
| outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909/oof.npy | outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234/oof.npy | 0.9931484265600895 |
| outputs/blends/20260508_183648_coordinate/blend_oof.npy | outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026/oof.npy | 0.9929840132451695 |
| outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909/oof.npy | outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026/oof.npy | 0.9913508809271996 |
| outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234/oof.npy | outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026/oof.npy | 0.9900220793337783 |
| outputs/blends/20260508_183648_coordinate/blend_oof.npy | outputs/stacks/20260508_183832_logistic/stack_oof.npy | 0.9878617399924341 |
| outputs/runs/20260508_182950_exp_xgb_public_depth8_seed1234/oof.npy | outputs/stacks/20260508_183832_logistic/stack_oof.npy | 0.986243499378388 |
| outputs/runs/20260508_182700_exp_xgb_public_baseline_seed909/oof.npy | outputs/stacks/20260508_183832_logistic/stack_oof.npy | 0.9859759320050153 |
| outputs/runs/20260508_183239_exp_xgb_combined_depth6_seed2026/oof.npy | outputs/stacks/20260508_183832_logistic/stack_oof.npy | 0.9818809985237932 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.