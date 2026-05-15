# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 19:54:03 | gpu_cat_public_long_seed8080 | catboost | public_recipe | 0.9521500082185872 | outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/oof.npy | outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/test.npy | outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/submission.csv | outputs/runs/20260509_180626_gpu_cat_public_long_seed8080 |  |
| 2026-05-09 21:14:00 | gpu_cat_public_reg_seed9091 | catboost | public_recipe | 0.9521180646228792 | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/test.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/submission.csv | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091 |  |
| 2026-05-09 18:06:26 | gpu_xgb_public_depth9_seed7070 | xgboost | public_recipe | 0.9519113669130176 | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/test.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/submission.csv | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070 |  |
| 2026-05-09 18:03:17 | gpu_xgb_public_depth8_seed6060 | xgboost | public_recipe | 0.9518438539023228 | outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/oof.npy | outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/test.npy | outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/submission.csv | outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 21:15:07 | 20260509_211406_coordinate | 0.953185607916926 | {"20260509_180626_gpu_cat_public_long_seed8080/oof": 0.27099972489443375, "20260509_195403_gpu_cat_public_reg_seed9091/oof": 0.25, "20260509_180317_gpu_xgb_public_depth9_seed7070/oof": 0.26691680895010117, "20260509_180005_gpu_xgb_public_depth8_seed6060/oof": 0.21208346615546525} | outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/blends/20260509_211406_coordinate/blend_test.npy | outputs/blends/20260509_211406_coordinate/blend_submission.csv | outputs/blends/20260509_211406_coordinate |  |
| 2026-05-09 21:15:13 | 20260509_211510_logistic | 0.9530487500022944 | stack_logistic | outputs/stacks/20260509_211510_logistic/stack_oof.npy | outputs/stacks/20260509_211510_logistic/stack_test.npy | outputs/stacks/20260509_211510_logistic/stack_submission.csv | outputs/stacks/20260509_211510_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/oof.npy | outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/partial_oof.npy | 1.0 |
| outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/oof.npy | outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/partial_oof.npy | 1.0 |
| outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/partial_oof.npy | 1.0 |
| outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/partial_oof.npy | 0.9999999999999998 |
| outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/partial_oof.npy | 0.9948718969717516 |
| outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/partial_oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/oof.npy | 0.9948718969717516 |
| outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/partial_oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/partial_oof.npy | 0.9948718969717516 |
| outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/oof.npy | 0.9948718969717516 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/partial_oof.npy | 0.9929451815168197 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_180626_gpu_cat_public_long_seed8080/oof.npy | 0.9929451815168197 |
| outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/partial_oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/partial_oof.npy | 0.9919535139273633 |
| outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/partial_oof.npy | 0.9919535139273633 |
| outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/oof.npy | 0.9919535139273633 |
| outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/partial_oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/oof.npy | 0.9919535139273633 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/oof.npy | 0.9917289537675194 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_195403_gpu_cat_public_reg_seed9091/partial_oof.npy | 0.9917289537675194 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/partial_oof.npy | 0.9879150070104334 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_180005_gpu_xgb_public_depth8_seed6060/oof.npy | 0.9879150070104334 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/partial_oof.npy | 0.9872280281119273 |
| outputs/blends/20260509_211406_coordinate/blend_oof.npy | outputs/runs/20260509_180317_gpu_xgb_public_depth9_seed7070/oof.npy | 0.9872280281119273 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.