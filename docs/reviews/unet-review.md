# Review: Medical Image Segmentation Review, The Success of U-Net

Azad et al., "Medical Image Segmentation Review: The Success of U-Net", IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024. This is the review paper of our four. Page, table and figure numbers below refer to the arXiv version, 2211.14830v1. Full references are in [references.bib](references.bib).

## Problem

U-Net is a very common network for medical image segmentation. It has an encoder that shrinks the image to collect context, a decoder that restores the size, and skip connections that pass fine detail from one side to the other (p. 2). Many variants have been proposed, and a reader cannot easily tell them apart or know which to use.

The authors set out to group the variants, explain what each group changes, and compare some of them under the same conditions (pp. 1-2).

## Data

The review covers more than 100 methods proposed up to September 2022 (p. 2). For its own experiments it uses three public datasets (pp. 26-27).

| Dataset | Content | Size and split | Source |
|---|---|---|---|
| ISIC 2018 | Skin lesion photographs | 2,594 images: 1,815 train, 259 validation, 520 test | p. 27 |
| SegPC 2021 | Microscope images of plasma cells | 775 images: 70% train, 10% validation, 20% test | p. 27 |
| Synapse | Abdominal CT, eight organ classes | 30 scans: 18 for training, 12 for validation | p. 27 |

## Method

As a literature review, the main tool is a **taxonomy**: variants are grouped by the part of U-Net they change. There are six groups (p. 2, Figure 2, p. 4). The authors note that one method can belong to more than one group (p. 3).

1. **Skip connection enhancements** add connections, process the features on the way, or change how encoder and decoder features are combined.
2. **Backbone design** replaces the basic convolution blocks, for example with residual, multi-resolution or recurrent blocks.
3. **Bottleneck enhancements** add attention or multi-scale modules at the lowest level.
4. **Transformers** are either added to a convolutional U-Net or replace its blocks.
5. **Rich representation** methods fuse several scales, imaging modalities or depth information.
6. **Probabilistic design** adds models of uncertainty, such as variational autoencoders or Markov random fields.

The diagram is our own simplified version of this grouping.

```mermaid
flowchart TD
    U[U-Net variants] --> S[Skip connections]
    U --> B[Backbone]
    U --> N[Bottleneck]
    U --> T[Transformers]
    U --> R[Rich representation]
    U --> P[Probabilistic design]
    S --> S1[More skip connections]
    S1 --> PP[UNet++]
```

**UNet++** is in the skip connection group, under methods that increase the number of skip connections (section 3.1.1, p. 7). The review describes it as U-Nets of different depths that share one encoder, joined by dense skip connections, so that training can learn which features to use (p. 7).

**Their experiments.** The authors trained eight networks themselves: U-Net, Attention U-Net, UNet++, Residual U-Net, MultiResUNet, TransUNet, UCTransNet and MISSFormer. They used PyTorch on one Nvidia RTX 3090 and no pretrained weights, to keep the comparison fair (p. 26).

## Results

The table lists Dice scores, where higher is better, for six of the eight networks, with model size. ISIC and SegPC are on a 0 to 1 scale and Synapse is in percent. GFLOPs measures the computation a network needs.

| Network | ISIC 2018 | SegPC 2021 | Synapse | Parameters (M) | GFLOPs |
|---|---|---|---|---|---|
| U-Net | 0.8674 | 0.8808 | 76.85 | 1.95 | 8.2 |
| UNet++ | 0.8822 | 0.9102 | 76.91 | 9.16 | 26.72 |
| Attention U-Net | 0.8820 | 0.9158 | 77.77 | 34.88 | 51.02 |
| TransUNet | 0.8499 | 0.8233 | 77.48 | 105.28 | 80.68 |
| UCTransNet | 0.8898 | 0.9174 | 78.23 | 66.43 | 32.99 |
| MISSFormer | 0.8657 | 0.8082 | 81.96 | 42.46 | 7.25 |

Dice values come from Table 2 and the last two columns from Table 3 (both p. 30).

The authors conclude that multi-scale features help, that MISSFormer is the strongest on the multi-organ task, and that there is a trade-off between accuracy and size (pp. 28-30, p. 33).

Our reading of the same table is that no network wins everywhere. UCTransNet is best on the two 2D datasets, MISSFormer is best on Synapse, and MISSFormer scores below plain U-Net on both ISIC and SegPC. UNet++ clearly improves on U-Net on SegPC, but on Synapse the two are almost the same.

## Strengths

- The grouping by changed component is easy to follow and helps a new reader place a method.
- Each group comes with its main idea and use cases in one summary table (Table 1, p. 25).
- The authors ran their own comparison instead of only copying published scores, and they report size and computation as well as accuracy (Tables 2 and 3, p. 30).
- They avoided pretrained weights (p. 26), which removes one source of unfairness.
- Code and a paper list are public (p. 1).

## Weaknesses

These points are our judgement.

- The conclusion says the two Transformer models, UCTransNet and MISSFormer, gain about 2% in Dice over the convolutional variants on all datasets (p. 33). Table 2 (p. 30) does not support this for MISSFormer on ISIC or SegPC.
- The conclusion also quotes Synapse scores of 0.81 for MISSFormer and 0.79 for U-Net (p. 33), while Table 2 gives 81.96 and 76.85 percent (p. 30).
- On Synapse, final scores are reported on the validation set (p. 27). There is no separate held-out test set.
- The experiments section does not state the number of epochs, optimiser, learning rate, batch size or augmentation (section 4, pp. 26-30). The text alone is not enough to repeat the study.
- Each score is a single number, with no repeated runs or spread (Table 2, p. 30). Small gaps may be noise.
- We found no search strategy or inclusion rule for the literature. The paper speaks of highly cited approaches (p. 2), which can favour older work.
- The CT experiments work on 2D slices only (p. 27), although the review also discusses 3D methods.

## Suggested improvements

- Describe how papers were searched and selected, so that the coverage can be checked.
- Give the full training settings in the paper itself and use the same tuning effort for every network.
- Repeat each experiment with several random seeds and report mean and standard deviation.
- Keep a separate test set for Synapse.
- Add a configured baseline such as nnU-Net, which the review mentions (p. 5) but does not include in its comparison (p. 26).
- Correct the statements in the conclusion so that they match the tables.

## Link to our work

We do not implement this review. It helps us place the two papers we reproduce. UNet++ is one of them, and the taxonomy puts it among the skip connection methods. The review's own comparison is a useful second opinion on UNet++, but its scores cannot be compared directly with the UNet++ paper or with our work, because the datasets and settings differ. It shows that the gain over U-Net can depend strongly on the dataset, so we should state our conclusions only for the data we test. The other paper we reproduce, MedMNIST v2, is about classification and falls outside this review. The review's weaknesses also give us a checklist: write down the settings, keep the test set separate, run more than one seed and report the spread.
