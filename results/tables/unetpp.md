| Model | Measure | Published | Ours (mean ± sd) | Target range | Result | Role |
| --- | --- | --- | --- | --- | --- | --- |
| U-Net | mean IoU | 90.57 ± 1.26 | 92.54 ± 0.34 | 89.31 to 91.83 | miss | reported only |
| U-Net | Dice/F1 | 83.64 ± 2.97 | 93.69 ± 0.19 | 80.67 to 86.61 | miss | reported only |
| UNet++ | mean IoU | 92.44 ± 1.20 | 92.77 ± 0.05 | 91.24 to 93.64 | pass | decides |
| UNet++ deep supervision | mean IoU | 92.37 ± 0.98 | 92.34 ± 0.10 | 91.39 to 93.35 | pass | reported only |
| UNet++ deep supervision | Dice/F1 | 90.14 ± 3.82 | 93.78 ± 0.05 | 86.32 to 93.96 | pass | reported only |

Verdict (UNet++ without deep supervision, mean IoU): **pass**. Its mean IoU is above that of our U-Net (directional only). Values in percent, seeds 0 to 2; sd is the sample standard deviation.
