# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 20:01:19 | exp_cat_public_seed2027 | catboost | public_recipe | 0.9521840370499752 | outputs/runs/20260508_185206_exp_cat_public_seed2027/oof.npy | outputs/runs/20260508_185206_exp_cat_public_seed2027/test.npy | outputs/runs/20260508_185206_exp_cat_public_seed2027/submission.csv | outputs/runs/20260508_185206_exp_cat_public_seed2027 |  |
| 2026-05-08 20:54:00 | exp_xgb_public_depth8_seed4321 | xgboost | public_recipe | 0.9519244158216968 | outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321/oof.npy | outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321/test.npy | outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321/submission.csv | outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321 |  |
| 2026-05-08 20:51:15 | exp_cat_public_shallow_seed3031 | catboost | public_recipe | 0.9516259078467594 | outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031/oof.npy | outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031/test.npy | outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031/submission.csv | outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-08 20:55:36 | 20260508_205406_coordinate | 0.9530102182994308 | {"20260508_185206_exp_cat_public_seed2027/oof": 0.4035526827026906, "20260508_200119_exp_cat_public_shallow_seed3031/oof": 0.17, "20260508_205115_exp_xgb_public_depth8_seed4321/oof": 0.42644731729730917} | outputs/blends/20260508_205406_coordinate/blend_oof.npy | outputs/blends/20260508_205406_coordinate/blend_test.npy | outputs/blends/20260508_205406_coordinate/blend_submission.csv | outputs/blends/20260508_205406_coordinate |  |
| 2026-05-08 20:55:42 | 20260508_205539_logistic | 0.9529124341370224 | stack_logistic | outputs/stacks/20260508_205539_logistic/stack_oof.npy | outputs/stacks/20260508_205539_logistic/stack_test.npy | outputs/stacks/20260508_205539_logistic/stack_submission.csv | outputs/stacks/20260508_205539_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/blends/20260508_205406_coordinate/blend_oof.npy | outputs/runs/20260508_185206_exp_cat_public_seed2027/oof.npy | 0.9945318745462982 |
| outputs/runs/20260508_185206_exp_cat_public_seed2027/oof.npy | outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031/oof.npy | 0.9945175347630621 |
| outputs/blends/20260508_205406_coordinate/blend_oof.npy | outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031/oof.npy | 0.9908652255502359 |
| outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321/oof.npy | outputs/stacks/20260508_205539_logistic/stack_oof.npy | 0.9884101492959574 |
| outputs/blends/20260508_205406_coordinate/blend_oof.npy | outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321/oof.npy | 0.9861360525372647 |
| outputs/blends/20260508_205406_coordinate/blend_oof.npy | outputs/stacks/20260508_205539_logistic/stack_oof.npy | 0.983169004630916 |
| outputs/runs/20260508_185206_exp_cat_public_seed2027/oof.npy | outputs/stacks/20260508_205539_logistic/stack_oof.npy | 0.9669977859569192 |
| outputs/runs/20260508_185206_exp_cat_public_seed2027/oof.npy | outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321/oof.npy | 0.9641879952884462 |
| outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031/oof.npy | outputs/stacks/20260508_205539_logistic/stack_oof.npy | 0.959982028718531 |
| outputs/runs/20260508_200119_exp_cat_public_shallow_seed3031/oof.npy | outputs/runs/20260508_205115_exp_xgb_public_depth8_seed4321/oof.npy | 0.958300668905138 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.