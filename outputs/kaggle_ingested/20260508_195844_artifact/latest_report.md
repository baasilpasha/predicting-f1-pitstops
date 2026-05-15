# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 02:55:28 | exp_cat_public_seed1357 | catboost | public_recipe | 0.9521102136750804 | outputs/runs/20260509_014030_exp_cat_public_seed1357/oof.npy | outputs/runs/20260509_014030_exp_cat_public_seed1357/test.npy | outputs/runs/20260509_014030_exp_cat_public_seed1357/submission.csv | outputs/runs/20260509_014030_exp_cat_public_seed1357 |  |
| 2026-05-09 01:37:40 | exp_xgb_public_depth8_seed9876 | xgboost | public_recipe | 0.9517742008035844 | outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876/oof.npy | outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876/test.npy | outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876/submission.csv | outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876 |  |
| 2026-05-09 01:40:29 | exp_xgb_public_depth7_seed2468 | xgboost | public_recipe | 0.9516435867048086 | outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468/oof.npy | outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468/test.npy | outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468/submission.csv | outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 02:56:00 | 20260509_025534_coordinate | 0.9529592277899996 | {"20260509_014030_exp_cat_public_seed1357/oof": 0.4803611738148984, "20260509_013435_exp_xgb_public_depth8_seed9876/oof": 0.3196388261851016, "20260509_013740_exp_xgb_public_depth7_seed2468/oof": 0.2} | outputs/blends/20260509_025534_coordinate/blend_oof.npy | outputs/blends/20260509_025534_coordinate/blend_test.npy | outputs/blends/20260509_025534_coordinate/blend_submission.csv | outputs/blends/20260509_025534_coordinate |  |
| 2026-05-09 02:56:07 | 20260509_025603_logistic | 0.9528408468906072 | stack_logistic | outputs/stacks/20260509_025603_logistic/stack_oof.npy | outputs/stacks/20260509_025603_logistic/stack_test.npy | outputs/stacks/20260509_025603_logistic/stack_submission.csv | outputs/stacks/20260509_025603_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876/oof.npy | outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468/oof.npy | 0.9931657542052738 |
| outputs/blends/20260509_025534_coordinate/blend_oof.npy | outputs/runs/20260509_014030_exp_cat_public_seed1357/oof.npy | 0.9923096485544889 |
| outputs/blends/20260509_025534_coordinate/blend_oof.npy | outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468/oof.npy | 0.9892824411564405 |
| outputs/blends/20260509_025534_coordinate/blend_oof.npy | outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876/oof.npy | 0.9889587348758291 |
| outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876/oof.npy | outputs/stacks/20260509_025603_logistic/stack_oof.npy | 0.9870600016272816 |
| outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468/oof.npy | outputs/stacks/20260509_025603_logistic/stack_oof.npy | 0.9867416665663222 |
| outputs/blends/20260509_025534_coordinate/blend_oof.npy | outputs/stacks/20260509_025603_logistic/stack_oof.npy | 0.9850176696152748 |
| outputs/runs/20260509_013740_exp_xgb_public_depth7_seed2468/oof.npy | outputs/runs/20260509_014030_exp_cat_public_seed1357/oof.npy | 0.9659231064432399 |
| outputs/runs/20260509_014030_exp_cat_public_seed1357/oof.npy | outputs/stacks/20260509_025603_logistic/stack_oof.npy | 0.9659038489594304 |
| outputs/runs/20260509_013435_exp_xgb_public_depth8_seed9876/oof.npy | outputs/runs/20260509_014030_exp_cat_public_seed1357/oof.npy | 0.9638549260112741 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.