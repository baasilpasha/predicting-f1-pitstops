# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 20:22:57 | gpu_cat_public_seed42 | catboost | public_recipe | 0.9522353752830456 | outputs/runs/20260508_190019_gpu_cat_public_seed42/oof.npy | outputs/runs/20260508_190019_gpu_cat_public_seed42/test.npy | outputs/runs/20260508_190019_gpu_cat_public_seed42/submission.csv | outputs/runs/20260508_190019_gpu_cat_public_seed42 |  |
| 2026-05-08 23:01:44 | gpu_cat_public_reg_seed2028 | catboost | public_recipe | 0.9520970276029594 | outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/oof.npy | outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/test.npy | outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/submission.csv | outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028 |  |
| 2026-05-08 21:45:32 | gpu_cat_public_seed777 | catboost | public_recipe | 0.9520795600859248 | outputs/runs/20260508_202257_gpu_cat_public_seed777/oof.npy | outputs/runs/20260508_202257_gpu_cat_public_seed777/test.npy | outputs/runs/20260508_202257_gpu_cat_public_seed777/submission.csv | outputs/runs/20260508_202257_gpu_cat_public_seed777 |  |
| 2026-05-08 23:53:18 | gpu_cat_public_shallow_seed4242 | catboost | public_recipe | 0.9516393017787542 | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/oof.npy | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/test.npy | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/submission.csv | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 23:56:26 | 20260508_235325_coordinate | 0.9526345632900596 | {"20260508_190019_gpu_cat_public_seed42/oof": 0.39, "20260508_202257_gpu_cat_public_seed777/oof": 0.2829487869235237, "20260508_214532_gpu_cat_public_reg_seed2028/oof": 0.2692579714045046, "20260508_230145_gpu_cat_public_shallow_seed4242/oof": 0.05779324167197144} | outputs/blends/20260508_235325_coordinate/blend_oof.npy | outputs/blends/20260508_235325_coordinate/blend_test.npy | outputs/blends/20260508_235325_coordinate/blend_submission.csv | outputs/blends/20260508_235325_coordinate |  |
| 2026-05-08 23:56:32 | 20260508_235629_logistic | 0.9525681904342064 | stack_logistic | outputs/stacks/20260508_235629_logistic/stack_oof.npy | outputs/stacks/20260508_235629_logistic/stack_test.npy | outputs/stacks/20260508_235629_logistic/stack_submission.csv | outputs/stacks/20260508_235629_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/blends/20260508_235325_coordinate/blend_oof.npy | outputs/runs/20260508_190019_gpu_cat_public_seed42/oof.npy | 0.9986262576036848 |
| outputs/blends/20260508_235325_coordinate/blend_oof.npy | outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/oof.npy | 0.9981916613075131 |
| outputs/blends/20260508_235325_coordinate/blend_oof.npy | outputs/runs/20260508_202257_gpu_cat_public_seed777/oof.npy | 0.9980320856058997 |
| outputs/blends/20260508_235325_coordinate/blend_oof.npy | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/oof.npy | 0.9964516853773072 |
| outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/oof.npy | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/oof.npy | 0.9954295014165796 |
| outputs/runs/20260508_190019_gpu_cat_public_seed42/oof.npy | outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/oof.npy | 0.9950973602564734 |
| outputs/runs/20260508_202257_gpu_cat_public_seed777/oof.npy | outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/oof.npy | 0.994997264309228 |
| outputs/runs/20260508_190019_gpu_cat_public_seed42/oof.npy | outputs/runs/20260508_202257_gpu_cat_public_seed777/oof.npy | 0.9947532123749658 |
| outputs/runs/20260508_190019_gpu_cat_public_seed42/oof.npy | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/oof.npy | 0.9939518534978344 |
| outputs/runs/20260508_202257_gpu_cat_public_seed777/oof.npy | outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/oof.npy | 0.9938500487100235 |
| outputs/blends/20260508_235325_coordinate/blend_oof.npy | outputs/stacks/20260508_235629_logistic/stack_oof.npy | 0.9765059840676502 |
| outputs/runs/20260508_202257_gpu_cat_public_seed777/oof.npy | outputs/stacks/20260508_235629_logistic/stack_oof.npy | 0.9760744196718106 |
| outputs/runs/20260508_190019_gpu_cat_public_seed42/oof.npy | outputs/stacks/20260508_235629_logistic/stack_oof.npy | 0.9760565424497967 |
| outputs/runs/20260508_214532_gpu_cat_public_reg_seed2028/oof.npy | outputs/stacks/20260508_235629_logistic/stack_oof.npy | 0.9729068387572839 |
| outputs/runs/20260508_230145_gpu_cat_public_shallow_seed4242/oof.npy | outputs/stacks/20260508_235629_logistic/stack_oof.npy | 0.9683111332501093 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.