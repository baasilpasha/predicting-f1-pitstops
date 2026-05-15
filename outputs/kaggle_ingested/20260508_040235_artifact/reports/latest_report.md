# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 10:30:50 | exp_xgb_public_depth5_seed314 | xgboost | public_recipe | 0.9498961775212668 | outputs/runs/20260508_102845_exp_xgb_public_depth5_seed314/oof.npy | outputs/runs/20260508_102845_exp_xgb_public_depth5_seed314/test.npy | outputs/runs/20260508_102845_exp_xgb_public_depth5_seed314/submission.csv | outputs/runs/20260508_102845_exp_xgb_public_depth5_seed314 |  |
| 2026-05-08 10:31:25 | exp_xgb_sequence_depth6_seed2718 | xgboost | sequence_v2 | 0.947876924255882 | outputs/runs/20260508_103050_exp_xgb_sequence_depth6_seed2718/oof.npy | outputs/runs/20260508_103050_exp_xgb_sequence_depth6_seed2718/test.npy | outputs/runs/20260508_103050_exp_xgb_sequence_depth6_seed2718/submission.csv | outputs/runs/20260508_103050_exp_xgb_sequence_depth6_seed2718 |  |
| 2026-05-08 10:32:31 | exp_lgbm_public_leaf96_seed1618 | lightgbm | public_recipe |  |  |  |  | outputs/runs/20260508_103231_FAILED_exp_lgbm_public_leaf96_seed1618 | FAILED: bin size 10624 cannot run on GPU |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 10:33:17 | 20260508_103238_coordinate | 0.9503281051664668 | {"20260508_102845_exp_xgb_public_depth5_seed314/oof": 0.71, "20260508_103050_exp_xgb_sequence_depth6_seed2718/oof": 0.29000000000000004} | outputs/blends/20260508_103238_coordinate/blend_oof.npy | outputs/blends/20260508_103238_coordinate/blend_test.npy | outputs/blends/20260508_103238_coordinate/blend_submission.csv | outputs/blends/20260508_103238_coordinate |  |
| 2026-05-08 10:33:23 | 20260508_103320_logistic | 0.9502801386619548 | stack_logistic | outputs/stacks/20260508_103320_logistic/stack_oof.npy | outputs/stacks/20260508_103320_logistic/stack_test.npy | outputs/stacks/20260508_103320_logistic/stack_submission.csv | outputs/stacks/20260508_103320_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/blends/20260508_103238_coordinate/blend_oof.npy | outputs/runs/20260508_102845_exp_xgb_public_depth5_seed314/oof.npy | 0.9985400599870001 |
| outputs/blends/20260508_103238_coordinate/blend_oof.npy | outputs/runs/20260508_103050_exp_xgb_sequence_depth6_seed2718/oof.npy | 0.9907600137323299 |
| outputs/blends/20260508_103238_coordinate/blend_oof.npy | outputs/stacks/20260508_103320_logistic/stack_oof.npy | 0.9866502122734231 |
| outputs/runs/20260508_102845_exp_xgb_public_depth5_seed314/oof.npy | outputs/stacks/20260508_103320_logistic/stack_oof.npy | 0.9851650557324938 |
| outputs/runs/20260508_102845_exp_xgb_public_depth5_seed314/oof.npy | outputs/runs/20260508_103050_exp_xgb_sequence_depth6_seed2718/oof.npy | 0.9819875274829822 |
| outputs/runs/20260508_103050_exp_xgb_sequence_depth6_seed2718/oof.npy | outputs/stacks/20260508_103320_logistic/stack_oof.npy | 0.9776458290756876 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.