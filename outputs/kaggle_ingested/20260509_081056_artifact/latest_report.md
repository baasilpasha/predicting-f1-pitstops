# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 04:17:47 | exp_cat_public_seed9090 | catboost | public_recipe | 0.9521224054423852 | outputs/runs/20260509_030339_exp_cat_public_seed9090/oof.npy | outputs/runs/20260509_030339_exp_cat_public_seed9090/test.npy | outputs/runs/20260509_030339_exp_cat_public_seed9090/submission.csv | outputs/runs/20260509_030339_exp_cat_public_seed9090 |  |
| 2026-05-09 05:31:44 | exp_cat_public_reg_seed1111 | catboost | public_recipe | 0.9520062403702424 | outputs/runs/20260509_041747_exp_cat_public_reg_seed1111/oof.npy | outputs/runs/20260509_041747_exp_cat_public_reg_seed1111/test.npy | outputs/runs/20260509_041747_exp_cat_public_reg_seed1111/submission.csv | outputs/runs/20260509_041747_exp_cat_public_reg_seed1111 |  |
| 2026-05-09 05:34:31 | exp_xgb_public_depth8_seed5555 | xgboost | public_recipe | 0.9518135696881992 | outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555/oof.npy | outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555/test.npy | outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555/submission.csv | outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 05:35:14 | 20260509_053438_coordinate | 0.9529963087031688 | {"20260509_030339_exp_cat_public_seed9090/oof": 0.34913793103448254, "20260509_041747_exp_cat_public_reg_seed1111/oof": 0.25, "20260509_053145_exp_xgb_public_depth8_seed5555/oof": 0.4008620689655172} | outputs/blends/20260509_053438_coordinate/blend_oof.npy | outputs/blends/20260509_053438_coordinate/blend_test.npy | outputs/blends/20260509_053438_coordinate/blend_submission.csv | outputs/blends/20260509_053438_coordinate |  |
| 2026-05-09 05:35:20 | 20260509_053517_logistic | 0.9529214582942308 | stack_logistic | outputs/stacks/20260509_053517_logistic/stack_oof.npy | outputs/stacks/20260509_053517_logistic/stack_test.npy | outputs/stacks/20260509_053517_logistic/stack_submission.csv | outputs/stacks/20260509_053517_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260509_030339_exp_cat_public_seed9090/oof.npy | outputs/runs/20260509_041747_exp_cat_public_reg_seed1111/oof.npy | 0.9952799464924811 |
| outputs/blends/20260509_053438_coordinate/blend_oof.npy | outputs/runs/20260509_030339_exp_cat_public_seed9090/oof.npy | 0.9946873277762275 |
| outputs/blends/20260509_053438_coordinate/blend_oof.npy | outputs/runs/20260509_041747_exp_cat_public_reg_seed1111/oof.npy | 0.9936708789850136 |
| outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555/oof.npy | outputs/stacks/20260509_053517_logistic/stack_oof.npy | 0.9877940708698687 |
| outputs/blends/20260509_053438_coordinate/blend_oof.npy | outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555/oof.npy | 0.9855725932986602 |
| outputs/blends/20260509_053438_coordinate/blend_oof.npy | outputs/stacks/20260509_053517_logistic/stack_oof.npy | 0.9828209431440957 |
| outputs/runs/20260509_030339_exp_cat_public_seed9090/oof.npy | outputs/stacks/20260509_053517_logistic/stack_oof.npy | 0.9673403356265745 |
| outputs/runs/20260509_041747_exp_cat_public_reg_seed1111/oof.npy | outputs/stacks/20260509_053517_logistic/stack_oof.npy | 0.9649938742460176 |
| outputs/runs/20260509_030339_exp_cat_public_seed9090/oof.npy | outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555/oof.npy | 0.9643211591507737 |
| outputs/runs/20260509_041747_exp_cat_public_reg_seed1111/oof.npy | outputs/runs/20260509_053145_exp_xgb_public_depth8_seed5555/oof.npy | 0.962910900244274 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.