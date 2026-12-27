| Configuration | Balanced accuracy | Accuracy | AUC | Macro F1 |
| --- | --- | --- | --- | --- |
| E0 baseline | 0.5076 ± 0.0233 | 0.7349 ± 0.0115 | 0.8980 ± 0.0078 | 0.5103 ± 0.0228 |
| E1, tau 0.5 | 0.5403 ± 0.0185 | 0.6961 ± 0.0295 | 0.8986 ± 0.0123 | 0.4926 ± 0.0293 |
| E1, tau 1 | 0.5256 ± 0.0171 | 0.6514 ± 0.0555 | 0.8947 ± 0.0116 | 0.4488 ± 0.0288 |
| E2, augmentation | 0.5518 ± 0.0140 | 0.7611 ± 0.0080 | 0.9299 ± 0.0054 | 0.5611 ± 0.0124 |
| **E3, tau 0.5 and augmentation (chosen)** | 0.6095 ± 0.0121 | 0.7470 ± 0.0048 | 0.9305 ± 0.0031 | 0.5697 ± 0.0135 |
| E3, tau 1 and augmentation | 0.6168 ± 0.0186 | 0.6989 ± 0.0063 | 0.9230 ± 0.0072 | 0.5255 ± 0.0128 |

Chosen configuration against E0: balanced accuracy gain +0.1018, 95% bootstrap interval +0.0564 to +0.1477; accuracy change +0.0122.

Gain above 0 with an interval that excludes 0: met. Accuracy drop at most 0.03: met. Enhancement: **success**.

Test set, mean ± sample sd over 5 seeds.
