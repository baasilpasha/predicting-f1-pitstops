# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 06:41:27 | gpu_cat_public_long_seed8888 | catboost | public_recipe | 0.9522819574323385 | outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/oof.npy | outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/test.npy | outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/submission.csv | outputs/runs/20260509_045637_gpu_cat_public_long_seed8888 |  |
| 2026-05-09 10:42:19 | gpu_cat_public_sqrtbalanced_seed31415 | catboost | public_recipe | 0.952205456247065 | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/test.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/submission.csv | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415 |  |
| 2026-05-09 09:22:12 | gpu_cat_public_depth9_seed42424 | catboost | public_recipe | 0.9521214577588248 | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/test.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/submission.csv | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424 |  |
| 2026-05-09 08:00:28 | gpu_cat_public_no_weights_seed9999 | catboost | public_recipe | 0.9519192171288008 | outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999/oof.npy | outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999/test.npy | outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999/submission.csv | outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 10:43:17 | 20260509_104226_coordinate | 0.9528521977184818 | {"20260509_045637_gpu_cat_public_long_seed8888/oof": 0.32280170879316483, "20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/oof": 0.25, "20260509_080029_gpu_cat_public_depth9_seed42424/oof": 0.20071644713421147, "20260509_064127_gpu_cat_public_no_weights_seed9999/oof": 0.2264818440726237} | outputs/blends/20260509_104226_coordinate/blend_oof.npy | outputs/blends/20260509_104226_coordinate/blend_test.npy | outputs/blends/20260509_104226_coordinate/blend_submission.csv | outputs/blends/20260509_104226_coordinate |  |
| 2026-05-09 10:43:25 | 20260509_104320_logistic | 0.9527582714080062 | stack_logistic | outputs/stacks/20260509_104320_logistic/stack_oof.npy | outputs/stacks/20260509_104320_logistic/stack_test.npy | outputs/stacks/20260509_104320_logistic/stack_submission.csv | outputs/stacks/20260509_104320_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/partial_oof.npy | 1.0 |
| outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/partial_oof.npy | 0.9999999999999999 |
| outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/oof.npy | outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/partial_oof.npy | 0.9999999999999999 |
| outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999/oof.npy | outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999/partial_oof.npy | 0.9999999999999998 |
| outputs/blends/20260509_104226_coordinate/blend_oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/oof.npy | 0.9972590389201497 |
| outputs/blends/20260509_104226_coordinate/blend_oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/partial_oof.npy | 0.9972590389201497 |
| outputs/blends/20260509_104226_coordinate/blend_oof.npy | outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/partial_oof.npy | 0.9958427458420122 |
| outputs/blends/20260509_104226_coordinate/blend_oof.npy | outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/oof.npy | 0.9958427458420122 |
| outputs/blends/20260509_104226_coordinate/blend_oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/oof.npy | 0.9952626751562873 |
| outputs/blends/20260509_104226_coordinate/blend_oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/partial_oof.npy | 0.9952626751562873 |
| outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/partial_oof.npy | 0.9947879503769298 |
| outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/oof.npy | 0.9947879503769298 |
| outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/partial_oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/oof.npy | 0.9947879503769298 |
| outputs/runs/20260509_045637_gpu_cat_public_long_seed8888/partial_oof.npy | outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/partial_oof.npy | 0.9947879503769298 |
| outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999/oof.npy | outputs/stacks/20260509_104320_logistic/stack_oof.npy | 0.9894286519989697 |
| outputs/runs/20260509_064127_gpu_cat_public_no_weights_seed9999/partial_oof.npy | outputs/stacks/20260509_104320_logistic/stack_oof.npy | 0.9894286519989697 |
| outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/oof.npy | 0.9890846972438323 |
| outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/partial_oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/partial_oof.npy | 0.9890846972438323 |
| outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/partial_oof.npy | 0.9890846972438323 |
| outputs/runs/20260509_080029_gpu_cat_public_depth9_seed42424/partial_oof.npy | outputs/runs/20260509_092213_gpu_cat_public_sqrtbalanced_seed31415/oof.npy | 0.9890846972438323 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.