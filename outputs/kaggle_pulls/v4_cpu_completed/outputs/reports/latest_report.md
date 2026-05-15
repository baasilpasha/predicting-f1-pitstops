# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 04:51:45 | xgb_public_recipe_diverse | xgboost | public_recipe | 0.9515222785241484 | outputs/runs/20260508_042924_xgb_public_recipe_diverse/oof.npy | outputs/runs/20260508_042924_xgb_public_recipe_diverse/test.npy | outputs/runs/20260508_042924_xgb_public_recipe_diverse/submission.csv | outputs/runs/20260508_042924_xgb_public_recipe_diverse |  |
| 2026-05-08 04:25:10 | cb_public_recipe_seed_42 | catboost | public_recipe |  |  |  |  | outputs/runs/20260508_042510_FAILED_cb_public_recipe_seed_42 | FAILED: catboost/cuda/cuda_lib/cuda_base.h:265: CUDA error 35: CUDA driver version is insufficient for CUDA runtime version |
| 2026-05-08 04:26:26 | cb_public_recipe_seed_777 | catboost | public_recipe |  |  |  |  | outputs/runs/20260508_042626_FAILED_cb_public_recipe_seed_777 | FAILED: catboost/cuda/cuda_lib/cuda_manager.cpp:201: Condition violated: `State == nullptr' |
| 2026-05-08 04:26:38 | cb_sequence_v2_seed_42 | catboost | sequence_v2 |  |  |  |  | outputs/runs/20260508_042638_FAILED_cb_sequence_v2_seed_42 | FAILED: catboost/cuda/cuda_lib/cuda_manager.cpp:201: Condition violated: `State == nullptr' |
| 2026-05-08 04:28:03 | cb_combined_seed_42 | catboost | combined |  |  |  |  | outputs/runs/20260508_042803_FAILED_cb_combined_seed_42 | FAILED: catboost/cuda/cuda_lib/cuda_manager.cpp:201: Condition violated: `State == nullptr' |
| 2026-05-08 04:29:23 | lgbm_public_recipe_diverse | lightgbm | public_recipe |  |  |  |  | outputs/runs/20260508_042923_FAILED_lgbm_public_recipe_diverse | FAILED: No OpenCL device found |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 04:52:02 | 20260508_045150_coordinate | 0.9515222785241484 | {"20260508_042924_xgb_public_recipe_diverse/oof": 1.0} | outputs/blends/20260508_045150_coordinate/blend_oof.npy | outputs/blends/20260508_045150_coordinate/blend_test.npy | outputs/blends/20260508_045150_coordinate/blend_submission.csv | outputs/blends/20260508_045150_coordinate |  |
| 2026-05-08 04:52:09 | 20260508_045206_logistic | 0.9514482399692242 | stack_logistic | outputs/stacks/20260508_045206_logistic/stack_oof.npy | outputs/stacks/20260508_045206_logistic/stack_test.npy | outputs/stacks/20260508_045206_logistic/stack_submission.csv | outputs/stacks/20260508_045206_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/blends/20260508_045150_coordinate/blend_oof.npy | outputs/runs/20260508_042924_xgb_public_recipe_diverse/oof.npy | 1.0 |
| outputs/blends/20260508_045150_coordinate/blend_oof.npy | outputs/stacks/20260508_045206_logistic/stack_oof.npy | 0.9881075392333456 |
| outputs/runs/20260508_042924_xgb_public_recipe_diverse/oof.npy | outputs/stacks/20260508_045206_logistic/stack_oof.npy | 0.9881075392333456 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.