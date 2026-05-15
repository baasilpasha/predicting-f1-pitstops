# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 19:12:08 | exp_cat_public_seed9090 | catboost | public_recipe | 0.9521280343164024 | outputs/runs/20260509_175936_exp_cat_public_seed9090/oof.npy | outputs/runs/20260509_175936_exp_cat_public_seed9090/test.npy | outputs/runs/20260509_175936_exp_cat_public_seed9090/submission.csv | outputs/runs/20260509_175936_exp_cat_public_seed9090 |  |
| 2026-05-09 20:24:18 | exp_cat_public_reg_seed1111 | catboost | public_recipe | 0.952048078473346 | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/test.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/submission.csv | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111 |  |
| 2026-05-09 20:27:01 | exp_xgb_public_depth8_seed5555 | xgboost | public_recipe | 0.9518135696881992 | outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/oof.npy | outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/test.npy | outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/submission.csv | outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 20:27:31 | 20260509_202707_coordinate | 0.9530100784681992 | {"20260509_175936_exp_cat_public_seed9090/oof": 0.3346153846153846, "20260509_191208_exp_cat_public_reg_seed1111/oof": 0.275, "20260509_202419_exp_xgb_public_depth8_seed5555/oof": 0.3903846153846152} | outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/blends/20260509_202707_coordinate/blend_test.npy | outputs/blends/20260509_202707_coordinate/blend_submission.csv | outputs/blends/20260509_202707_coordinate |  |
| 2026-05-09 20:27:37 | 20260509_202733_logistic | 0.9529380492145452 | stack_logistic | outputs/stacks/20260509_202733_logistic/stack_oof.npy | outputs/stacks/20260509_202733_logistic/stack_test.npy | outputs/stacks/20260509_202733_logistic/stack_submission.csv | outputs/stacks/20260509_202733_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260509_175936_exp_cat_public_seed9090/oof.npy | outputs/runs/20260509_175936_exp_cat_public_seed9090/partial_oof.npy | 1.0 |
| outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/oof.npy | outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/partial_oof.npy | 1.0 |
| outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/partial_oof.npy | 0.9999999999999999 |
| outputs/runs/20260509_175936_exp_cat_public_seed9090/oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/oof.npy | 0.9952828066996009 |
| outputs/runs/20260509_175936_exp_cat_public_seed9090/partial_oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/oof.npy | 0.9952828066996009 |
| outputs/runs/20260509_175936_exp_cat_public_seed9090/partial_oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/partial_oof.npy | 0.9952828066996009 |
| outputs/runs/20260509_175936_exp_cat_public_seed9090/oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/partial_oof.npy | 0.9952828066996009 |
| outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/runs/20260509_175936_exp_cat_public_seed9090/oof.npy | 0.9948397744692178 |
| outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/runs/20260509_175936_exp_cat_public_seed9090/partial_oof.npy | 0.9948397744692178 |
| outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/oof.npy | 0.9940656178680626 |
| outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/partial_oof.npy | 0.9940656178680626 |
| outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/oof.npy | outputs/stacks/20260509_202733_logistic/stack_oof.npy | 0.9877442197148267 |
| outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/partial_oof.npy | outputs/stacks/20260509_202733_logistic/stack_oof.npy | 0.9877442197148267 |
| outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/oof.npy | 0.9850948350855563 |
| outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/runs/20260509_202419_exp_xgb_public_depth8_seed5555/partial_oof.npy | 0.9850948350855563 |
| outputs/blends/20260509_202707_coordinate/blend_oof.npy | outputs/stacks/20260509_202733_logistic/stack_oof.npy | 0.9825205409070205 |
| outputs/runs/20260509_175936_exp_cat_public_seed9090/partial_oof.npy | outputs/stacks/20260509_202733_logistic/stack_oof.npy | 0.9673781228570588 |
| outputs/runs/20260509_175936_exp_cat_public_seed9090/oof.npy | outputs/stacks/20260509_202733_logistic/stack_oof.npy | 0.9673781228570588 |
| outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/partial_oof.npy | outputs/stacks/20260509_202733_logistic/stack_oof.npy | 0.9651285285406925 |
| outputs/runs/20260509_191208_exp_cat_public_reg_seed1111/oof.npy | outputs/stacks/20260509_202733_logistic/stack_oof.npy | 0.9651285285406925 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.