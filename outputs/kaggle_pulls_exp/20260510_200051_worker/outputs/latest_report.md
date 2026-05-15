# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-10 06:46:53 | exp_cat_public_seed9090 | catboost | public_recipe | 0.9521132634144114 | outputs/runs/20260510_053423_exp_cat_public_seed9090/oof.npy | outputs/runs/20260510_053423_exp_cat_public_seed9090/test.npy | outputs/runs/20260510_053423_exp_cat_public_seed9090/submission.csv | outputs/runs/20260510_053423_exp_cat_public_seed9090 |  |
| 2026-05-10 07:59:14 | exp_cat_public_reg_seed1111 | catboost | public_recipe | 0.9520312405221936 | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/test.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/submission.csv | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111 |  |
| 2026-05-10 08:01:58 | exp_xgb_public_depth8_seed5555 | xgboost | public_recipe | 0.9518135696881992 | outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/oof.npy | outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/test.npy | outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/submission.csv | outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-10 08:02:28 | 20260510_080204_coordinate | 0.9530041161529786 | {"20260510_053423_exp_cat_public_seed9090/oof": 0.3483870967741934, "20260510_064653_exp_cat_public_reg_seed1111/oof": 0.2516129032258064, "20260510_075914_exp_xgb_public_depth8_seed5555/oof": 0.4} | outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/blends/20260510_080204_coordinate/blend_test.npy | outputs/blends/20260510_080204_coordinate/blend_submission.csv | outputs/blends/20260510_080204_coordinate |  |
| 2026-05-10 08:02:34 | 20260510_080231_logistic | 0.952939398790894 | stack_logistic | outputs/stacks/20260510_080231_logistic/stack_oof.npy | outputs/stacks/20260510_080231_logistic/stack_test.npy | outputs/stacks/20260510_080231_logistic/stack_submission.csv | outputs/stacks/20260510_080231_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/runs/20260510_053423_exp_cat_public_seed9090/oof.npy | outputs/runs/20260510_053423_exp_cat_public_seed9090/partial_oof.npy | 1.0 |
| outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/partial_oof.npy | 1.0 |
| outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/oof.npy | outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/partial_oof.npy | 1.0 |
| outputs/runs/20260510_053423_exp_cat_public_seed9090/oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/oof.npy | 0.9952593415248144 |
| outputs/runs/20260510_053423_exp_cat_public_seed9090/partial_oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/oof.npy | 0.9952593415248144 |
| outputs/runs/20260510_053423_exp_cat_public_seed9090/partial_oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/partial_oof.npy | 0.9952593415248144 |
| outputs/runs/20260510_053423_exp_cat_public_seed9090/oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/partial_oof.npy | 0.9952593415248144 |
| outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/runs/20260510_053423_exp_cat_public_seed9090/oof.npy | 0.9946859950161911 |
| outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/runs/20260510_053423_exp_cat_public_seed9090/partial_oof.npy | 0.9946859950161911 |
| outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/oof.npy | 0.9936997136539946 |
| outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/partial_oof.npy | 0.9936997136539946 |
| outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/oof.npy | outputs/stacks/20260510_080231_logistic/stack_oof.npy | 0.9877560169393105 |
| outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/partial_oof.npy | outputs/stacks/20260510_080231_logistic/stack_oof.npy | 0.9877560169393105 |
| outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/oof.npy | 0.9855169970147154 |
| outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/runs/20260510_075914_exp_xgb_public_depth8_seed5555/partial_oof.npy | 0.9855169970147154 |
| outputs/blends/20260510_080204_coordinate/blend_oof.npy | outputs/stacks/20260510_080231_logistic/stack_oof.npy | 0.9828170411132995 |
| outputs/runs/20260510_053423_exp_cat_public_seed9090/partial_oof.npy | outputs/stacks/20260510_080231_logistic/stack_oof.npy | 0.9673505134868007 |
| outputs/runs/20260510_053423_exp_cat_public_seed9090/oof.npy | outputs/stacks/20260510_080231_logistic/stack_oof.npy | 0.9673505134868007 |
| outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/partial_oof.npy | outputs/stacks/20260510_080231_logistic/stack_oof.npy | 0.965069979281788 |
| outputs/runs/20260510_064653_exp_cat_public_reg_seed1111/oof.npy | outputs/stacks/20260510_080231_logistic/stack_oof.npy | 0.965069979281788 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.