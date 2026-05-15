# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 01:25:40 | exp_cat_public_seed1357 | catboost | public_recipe | 0.9521266033073936 | outputs/runs/20260509_001053_exp_cat_public_seed1357/oof.npy | outputs/runs/20260509_001053_exp_cat_public_seed1357/test.npy | outputs/runs/20260509_001053_exp_cat_public_seed1357/submission.csv | outputs/runs/20260509_001053_exp_cat_public_seed1357 |  |
| 2026-05-09 00:08:13 | exp_xgb_public_depth8_seed9876 | xgboost | public_recipe | 0.9517742008035844 | outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876/oof.npy | outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876/test.npy | outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876/submission.csv | outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876 |  |
| 2026-05-09 00:10:52 | exp_xgb_public_depth7_seed2468 | xgboost | public_recipe | 0.9516435867048086 | outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468/oof.npy | outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468/test.npy | outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468/submission.csv | outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 01:27:22 | 20260509_012546_coordinate | 0.9529627476459654 | {"20260509_000521_exp_xgb_public_depth8_seed9876/oof": 0.3050775783813979, "20260509_000813_exp_xgb_public_depth7_seed2468/oof": 0.21, "20260509_001053_exp_cat_public_seed1357/oof": 0.4849224216186018} | outputs/blends/20260509_012546_coordinate/blend_oof.npy | outputs/blends/20260509_012546_coordinate/blend_test.npy | outputs/blends/20260509_012546_coordinate/blend_submission.csv | outputs/blends/20260509_012546_coordinate |  |
| 2026-05-09 01:27:28 | 20260509_012725_logistic | 0.9528454881943516 | stack_logistic | outputs/stacks/20260509_012725_logistic/stack_oof.npy | outputs/stacks/20260509_012725_logistic/stack_test.npy | outputs/stacks/20260509_012725_logistic/stack_submission.csv | outputs/stacks/20260509_012725_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876/oof.npy | outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468/oof.npy | 0.9931657542052738 |
| outputs/blends/20260509_012546_coordinate/blend_oof.npy | outputs/runs/20260509_001053_exp_cat_public_seed1357/oof.npy | 0.9924828546008868 |
| outputs/blends/20260509_012546_coordinate/blend_oof.npy | outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468/oof.npy | 0.9891969692917775 |
| outputs/blends/20260509_012546_coordinate/blend_oof.npy | outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876/oof.npy | 0.9887182890889359 |
| outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876/oof.npy | outputs/stacks/20260509_012725_logistic/stack_oof.npy | 0.987041677248793 |
| outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468/oof.npy | outputs/stacks/20260509_012725_logistic/stack_oof.npy | 0.9867094116129721 |
| outputs/blends/20260509_012546_coordinate/blend_oof.npy | outputs/stacks/20260509_012725_logistic/stack_oof.npy | 0.9849108912048504 |
| outputs/runs/20260509_001053_exp_cat_public_seed1357/oof.npy | outputs/stacks/20260509_012725_logistic/stack_oof.npy | 0.9659650936786646 |
| outputs/runs/20260509_000813_exp_xgb_public_depth7_seed2468/oof.npy | outputs/runs/20260509_001053_exp_cat_public_seed1357/oof.npy | 0.9659350641150418 |
| outputs/runs/20260509_000521_exp_xgb_public_depth8_seed9876/oof.npy | outputs/runs/20260509_001053_exp_cat_public_seed1357/oof.npy | 0.9638866561509428 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.