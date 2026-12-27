# Review: UNet++

Zhou et al., "UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation", IEEE Transactions on Medical Imaging, 2020. Page and table numbers below refer to the arXiv version, 1912.05074. Full references are in [references.bib](references.bib).

## Problem

Segmentation means giving a label to every pixel, for example "nucleus" or "background". U-Net, widely used for this, has an encoder that shrinks the image to capture meaning, a decoder that enlarges it again, and skip connections that pass fine detail from one side to the other (p. 1).

The authors point to two limits (p. 1). The best depth of the network is not known in advance and depends on the task. The skip connections only join encoder and decoder features of the same size, and nothing guarantees that these are the best features to combine.

## Data

The paper uses six medical segmentation datasets (Table II): electron microscopy, cells, nuclei, brain tumours, liver and lung nodules. The first five are treated as 2D tasks and lung nodules as 3D (Table IV).

We reproduce only the nuclei task. It comes from the Data Science Bowl 2018 and has 670 images of different microscopy types (p. 5). The images are split at random into 50% training, 20% validation and 30% test (p. 5). The network sees patches of 96 × 96 pixels, taken every 32 pixels for training and validation and every 1 pixel for testing (p. 5).

## Method

UNet++ can be seen as several U-Nets of different depths placed inside one another, sharing one encoder (p. 2).

Dense skip connections replace the plain skip line of U-Net with a chain of small convolution blocks. Each block receives the outputs of all earlier blocks at the same resolution, plus the upsampled output of the block one level below (p. 3, Eq. 1). Features are therefore mixed step by step before they reach the decoder.

For deep supervision, extra outputs are placed on the full-resolution blocks, and each one is trained against the true mask (p. 4). The loss adds cross-entropy, which judges each pixel, to a Dice term, which judges overlap, with equal weight for every output (p. 4).

Deep supervision also allows pruning. One of the earlier outputs can be used at test time and the unused part of the network removed, which saves time and memory (p. 4; p. 7).

Our simplified diagram has fewer levels than the paper's network.

```mermaid
flowchart TD
    A["Encoder, full size"] --> B["Encoder, half size"]
    B --> C["Encoder, quarter size"]
    A --> D["Block 1, full size"]
    B -- upsample --> D
    B --> E["Decoder, half size"]
    C -- upsample --> E
    A --> F["Block 2, full size"]
    D --> F
    E -- upsample --> F
    D -.-> O1["Output 1 (deep supervision)"]
    F -.-> O2["Output 2 (deep supervision)"]
```

The models are trained in Keras with Adam, learning rate 0.0003, and early stopping on the validation set (p. 5).

## Results

The main score is IoU (intersection over union), the overlap between the predicted and true regions divided by their union. The table gives mean IoU in percent with standard deviation over 20 trials (Table IV). "DS" means deep supervision.

| Model | Parameters | Nuclei | Cell | Liver | Source |
|---|---|---|---|---|---|
| U-Net | 7.8M | 90.57 ± 1.26 | 88.73 ± 1.64 | 79.90 ± 1.38 | (Table IV) |
| Wide U-Net | 9.1M | 90.47 ± 1.15 | 88.91 ± 1.43 | 80.25 ± 1.31 | (Table IV) |
| UNet++ without DS | 9.0M | 92.44 ± 1.20 | 91.03 ± 1.34 | 82.51 ± 1.29 | (Table IV) |
| UNet++ with DS | 9.0M | 92.37 ± 0.98 | 91.21 ± 0.98 | 82.60 ± 1.11 | (Table IV) |

The authors claim that UNet++ consistently beats the baselines (p. 1). On nuclei, deep supervision does not raise the mean (Table IV), and the authors themselves say it helps only marginally on several datasets (p. 5).

For pruning, the second-largest pruned model cuts inference time by 32.2% and memory by 75.6% on average, while losing 0.6 points of IoU (p. 7).

## Strengths

- Each design change is added one step at a time and measured (Table I).
- The wider U-Net has a similar number of parameters to UNet++ and still scores lower (Table IV), so model size alone is unlikely to explain the gain.
- The tests cover several imaging methods (Table II), repeated trials and significance testing (Table IV).
- The authors released their code (p. 1).

## Weaknesses

The paper does not define IoU. It names it as a metric (p. 5) but gives no formula, threshold or averaging rule. It does not say whether the background counts as a class.

The reported IoU and F1 values do not fit together. For nuclei, U-Net has F1 83.64 and IoU 90.57, and UNet++ with deep supervision has F1 90.14 and IoU 92.37 (Tables VI and IV). For one predicted mask and one true mask, F1 = 2·IoU / (1 + IoU), so plain foreground F1 can never be below IoU, and the same holds for averages taken in the same way; the reported IoU must therefore use another definition or another way of averaging. Table V shows a similar pattern with a different backbone, where U-Net has Dice 75.73 and IoU 91.03 (Table V).

The text and tables also disagree. The text says the wide U-Net consistently beats U-Net (p. 5), but on nuclei it is slightly lower (Table IV). The text also gives the nuclei gain over the wide U-Net as 1.71 points (p. 5), while the table values differ by 1.97 (our calculation from Table IV).

The loss formula is unusual too. As printed, the Dice part is a ratio for each pixel inside the sum, and the cross-entropy part has only the term for the positive label (Eq. 2). We think this is not the usual soft Dice loss, and the released code uses a different form (UNet++ repository).

Details needed for reproduction are missing. For the nuclei task we found no batch size, stopping patience or data augmentation in the paper (p. 5). The list of images in each split is not given, and it is not clear whether the trials reuse one split (p. 5; Table IV).

Training also used three GPUs with 12 GB each (p. 5).

## Suggested improvements

- Define every metric with its formula, threshold and averaging rule, and report foreground IoU and Dice from the same predictions.
- Publish the split lists and the full training settings.
- Report results for each microscopy type in the nuclei data, since the images are mixed (p. 5).
- Compare with the baselines over several random splits.

## Link to our work

The project implements U-Net and UNet++ in PyTorch and trains three setups on the nuclei data: U-Net, UNet++ without deep supervision and UNet++ with it, with 3 seeds each (our protocol). We follow the paper's split ratio, patch size, optimiser and learning rate (p. 5), and its channel widths from 32 to 512 (Table III).

We differ in using our own random split, a test stride of 16 to save time (our protocol), and the loss from the authors' code.

Because IoU is undefined, we fixed our main metric before training. It follows the `mean_iou` function in the authors' repository, which averages background and nucleus IoU over thresholds from 0.50 to 0.95 in steps of 0.05 (UNet++ repository). We cannot confirm the paper used it, and the same file also has a plain foreground IoU function. We therefore report foreground Dice and IoU as well. The pass rule is that our UNet++ without deep supervision falls within 92.44 ± 1.20 (Table IV). UNet++ passes with a mean IoU of 92.77 (see the [results](../protocols/unetpp.md#results)).
