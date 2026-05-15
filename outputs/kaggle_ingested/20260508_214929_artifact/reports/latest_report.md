# latest_report.md

## Best Single Models
| time | name | model | feature_set | auc | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 03:24:55 | gpu_cat_public_seed6262 | catboost | public_recipe | 0.9521768903336418 | outputs/runs/20260509_020422_gpu_cat_public_seed6262/oof.npy | outputs/runs/20260509_020422_gpu_cat_public_seed6262/test.npy | outputs/runs/20260509_020422_gpu_cat_public_seed6262/submission.csv | outputs/runs/20260509_020422_gpu_cat_public_seed6262 |  |
| 2026-05-09 02:04:22 | gpu_cat_public_seed5151 | catboost | public_recipe | 0.9521292158219876 | outputs/runs/20260509_004254_gpu_cat_public_seed5151/oof.npy | outputs/runs/20260509_004254_gpu_cat_public_seed5151/test.npy | outputs/runs/20260509_004254_gpu_cat_public_seed5151/submission.csv | outputs/runs/20260509_004254_gpu_cat_public_seed5151 |  |
| 2026-05-09 04:34:57 | gpu_cat_combined_seed7373 | catboost | combined | 0.9519519362380188 | outputs/runs/20260509_032456_gpu_cat_combined_seed7373/oof.npy | outputs/runs/20260509_032456_gpu_cat_combined_seed7373/test.npy | outputs/runs/20260509_032456_gpu_cat_combined_seed7373/submission.csv | outputs/runs/20260509_032456_gpu_cat_combined_seed7373 |  |
| 2026-05-09 04:45:42 | gpu_cat_sequence_seed8484 | catboost | sequence_v2 | 0.9491029952712304 | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/oof.npy | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/test.npy | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/submission.csv | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484 |  |

## Best Blends
| time | name | auc | weights | oof_path | test_path | submission_path | run_dir | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-09 04:46:48 | 20260509_044547_coordinate | 0.9527557163484972 | {"20260509_020422_gpu_cat_public_seed6262/oof": 0.34167885617750676, "20260509_004254_gpu_cat_public_seed5151/oof": 0.30308102762726885, "20260509_032456_gpu_cat_combined_seed7373/oof": 0.25, "20260509_043458_gpu_cat_sequence_seed8484/oof": 0.10524011619522448} | outputs/blends/20260509_044547_coordinate/blend_oof.npy | outputs/blends/20260509_044547_coordinate/blend_test.npy | outputs/blends/20260509_044547_coordinate/blend_submission.csv | outputs/blends/20260509_044547_coordinate |  |
| 2026-05-09 04:46:54 | 20260509_044651_logistic | 0.9526744806820376 | stack_logistic | outputs/stacks/20260509_044651_logistic/stack_oof.npy | outputs/stacks/20260509_044651_logistic/stack_test.npy | outputs/stacks/20260509_044651_logistic/stack_submission.csv | outputs/stacks/20260509_044651_logistic | stack |

## Correlations
| a | b | corr |
| --- | --- | --- |
| outputs/blends/20260509_044547_coordinate/blend_oof.npy | outputs/runs/20260509_020422_gpu_cat_public_seed6262/oof.npy | 0.9981077923047961 |
| outputs/blends/20260509_044547_coordinate/blend_oof.npy | outputs/runs/20260509_004254_gpu_cat_public_seed5151/oof.npy | 0.9979142866739482 |
| outputs/blends/20260509_044547_coordinate/blend_oof.npy | outputs/runs/20260509_032456_gpu_cat_combined_seed7373/oof.npy | 0.9974363655981314 |
| outputs/runs/20260509_004254_gpu_cat_public_seed5151/oof.npy | outputs/runs/20260509_020422_gpu_cat_public_seed6262/oof.npy | 0.9948717752549535 |
| outputs/runs/20260509_004254_gpu_cat_public_seed5151/oof.npy | outputs/runs/20260509_032456_gpu_cat_combined_seed7373/oof.npy | 0.9934835830498036 |
| outputs/runs/20260509_020422_gpu_cat_public_seed6262/oof.npy | outputs/runs/20260509_032456_gpu_cat_combined_seed7373/oof.npy | 0.9934768020940052 |
| outputs/blends/20260509_044547_coordinate/blend_oof.npy | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/oof.npy | 0.987592788570254 |
| outputs/runs/20260509_032456_gpu_cat_combined_seed7373/oof.npy | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/oof.npy | 0.9850272479413132 |
| outputs/runs/20260509_004254_gpu_cat_public_seed5151/oof.npy | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/oof.npy | 0.9816878167269771 |
| outputs/runs/20260509_020422_gpu_cat_public_seed6262/oof.npy | outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/oof.npy | 0.9816439993835404 |
| outputs/blends/20260509_044547_coordinate/blend_oof.npy | outputs/stacks/20260509_044651_logistic/stack_oof.npy | 0.9758725037772135 |
| outputs/runs/20260509_004254_gpu_cat_public_seed5151/oof.npy | outputs/stacks/20260509_044651_logistic/stack_oof.npy | 0.9747552236353682 |
| outputs/runs/20260509_020422_gpu_cat_public_seed6262/oof.npy | outputs/stacks/20260509_044651_logistic/stack_oof.npy | 0.9745207049062861 |
| outputs/runs/20260509_032456_gpu_cat_combined_seed7373/oof.npy | outputs/stacks/20260509_044651_logistic/stack_oof.npy | 0.972910382199301 |
| outputs/runs/20260509_043458_gpu_cat_sequence_seed8484/oof.npy | outputs/stacks/20260509_044651_logistic/stack_oof.npy | 0.9605735884855565 |

## Suspicious Results
None flagged.

## Submissions
No registered submissions yet.

## Next Recommended Experiments
- Run CatBoost public_recipe seed variants on Kaggle GPU.
- Add more structurally diverse CatBoost variants only if OOF correlation is not too high.
- Blend all registered OOF predictions after each worker pull.
- Try stack only after at least 4 strong OOF sources exist.