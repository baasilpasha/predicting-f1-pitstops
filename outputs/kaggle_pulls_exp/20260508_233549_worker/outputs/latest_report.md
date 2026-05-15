# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 22:38:47 | exp_cat_public_seed2027 | catboost | public_recipe | 0.9522042079816644 | outputs/runs/20260508_213004_exp_cat_public_seed2027/oof.npy | outputs/runs/20260508_213004_exp_cat_public_seed2027/test.npy | outputs/runs/20260508_213004_exp_cat_public_seed2027/submission.csv | outputs/runs/20260508_213004_exp_cat_public_seed2027 |  |
| 2026-05-08 23:30:29 | exp_xgb_public_depth8_seed4321 | xgboost | public_recipe | 0.9519244158216968 | outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321/oof.npy | outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321/test.npy | outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321/submission.csv | outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321 |  |
| 2026-05-08 23:27:51 | exp_cat_public_shallow_seed3031 | catboost | public_recipe | 0.9516024735898772 | outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031/oof.npy | outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031/test.npy | outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031/submission.csv | outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 23:32:01 | 20260508_233034_coordinate | 0.9530161784023374 | {"20260508_213004_exp_cat_public_seed2027/oof": 0.41087759467685253, "20260508_223847_exp_cat_public_shallow_seed3031/oof": 0.15912240532314742, "20260508_232751_exp_xgb_public_depth8_seed4321/oof": 0.43} | outputs/blends/20260508_233034_coordinate/blend_oof.npy | outputs/blends/20260508_233034_coordinate/blend_test.npy | outputs/blends/20260508_233034_coordinate/blend_submission.csv | outputs/blends/20260508_233034_coordinate |  |
| 2026-05-08 23:32:07 | 20260508_233204_logistic | 0.952913646907804 | stack_logistic | outputs/stacks/20260508_233204_logistic/stack_oof.npy | outputs/stacks/20260508_233204_logistic/stack_test.npy | outputs/stacks/20260508_233204_logistic/stack_submission.csv | outputs/stacks/20260508_233204_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260508_213004_exp_cat_public_seed2027/oof.npy | outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031/oof.npy | 0.994498527718517 |
| outputs/blends/20260508_233034_coordinate/blend_oof.npy | outputs/runs/20260508_213004_exp_cat_public_seed2027/oof.npy | 0.9944772373932755 |
| outputs/blends/20260508_233034_coordinate/blend_oof.npy | outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031/oof.npy | 0.9906432525612775 |
| outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321/oof.npy | outputs/stacks/20260508_233204_logistic/stack_oof.npy | 0.9884145628857551 |
| outputs/blends/20260508_233034_coordinate/blend_oof.npy | outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321/oof.npy | 0.9863558909061018 |
| outputs/blends/20260508_233034_coordinate/blend_oof.npy | outputs/stacks/20260508_233204_logistic/stack_oof.npy | 0.9833263171771252 |
| outputs/runs/20260508_213004_exp_cat_public_seed2027/oof.npy | outputs/stacks/20260508_233204_logistic/stack_oof.npy | 0.9670902991631036 |
| outputs/runs/20260508_213004_exp_cat_public_seed2027/oof.npy | outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321/oof.npy | 0.9643095772268265 |
| outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031/oof.npy | outputs/stacks/20260508_233204_logistic/stack_oof.npy | 0.9599407266577715 |
| outputs/runs/20260508_223847_exp_cat_public_shallow_seed3031/oof.npy | outputs/runs/20260508_232751_exp_xgb_public_depth8_seed4321/oof.npy | 0.9583387307252107 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.