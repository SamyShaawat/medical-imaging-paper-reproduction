# Review: nnU-Net

Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation", Nature Methods, 2021. We read the arXiv version, 1904.08128v2, titled "Automated Design of Deep Learning Methods for Biomedical Image Segmentation", so every page, table and figure below refers to it. Full references are in [references.bib](references.bib).

## Problem

Segmentation means marking which pixels or voxels of a medical image belong to an organ, a tumour or a cell. Deep learning does this well, but someone has to choose the network shape, the preprocessing and the training settings. The authors argue that this needs expert experience, is often done by trial and error, and that settings which work on one dataset may fail on another (p. 2).

Many papers also propose changes to U-Net. The authors' hypothesis is that a basic U-Net is still hard to beat if everything around it is set up well (p. 2).

## Data

The authors test on 10 segmentation challenges with 19 datasets and 49 tasks, covering MRI, CT and electron microscopy (p. 5). The method was developed on the 10 training sets of the Medical Segmentation Decathlon, and the other datasets were used only for testing (p. 5).

The datasets differ a lot. The number of training cases goes from 3 for the electron microscopy set to 484 for the brain tumour set (Table A.1, p. 23). Image size, voxel spacing and class balance also vary widely (Figure 5, p. 9).

## Method

nnU-Net is not a new network. It is a set of decisions about how to build and train a U-Net for a given dataset.

It first computes a **dataset fingerprint** from the training data: image sizes before and after cropping away empty borders, voxel spacing, image modality, number of classes, number of cases, and simple statistics of the intensities inside the labelled regions (p. 16).

The settings fall into three groups, which the paper calls blueprint, inferred and empirical (p. 3).

- **Fixed** settings are the same for every dataset. They include a plain U-Net with instance normalisation, a loss that combines Dice and cross-entropy, the optimiser and learning rate schedule, a training length of 1000 epochs, and strong data augmentation (pp. 16-17).
- **Rule-based** settings are calculated from the fingerprint with written rules. CT images are normalised with statistics from the whole training set, while other images are normalised one by one (p. 17). The voxel spacing is usually the median of the training cases (p. 18). The patch size starts at the median image shape and is reduced until the network fits in GPU memory, and the batch size is at least 2 (pp. 18-19).
- **Empirical** settings are chosen by trying them in cross-validation: which model or pair of models to use, and whether to keep only the largest connected region of a prediction (pp. 19-20).

There are three configurations (p. 3). A 2D U-Net works slice by slice. A 3D full resolution U-Net works on 3D patches. A 3D cascade first segments a downsampled image and then refines that result at full resolution. The cascade is built only when the full resolution patch covers a small part of the image, under 12.5% of the median shape (p. 19).

**Ensembling** means averaging the class probabilities of several models. nnU-Net can pick a single configuration or a pair, using the Dice score in cross-validation (p. 19). The models from the five cross-validation folds are also averaged when predicting test cases (p. 25).

The diagram is our own.

```mermaid
flowchart LR
    D[Training data] --> F[Dataset fingerprint]
    F --> R[Rule-based settings]
    X[Fixed settings] --> T[Train the configurations<br/>with cross-validation]
    R --> T
    T --> E[Pick best model or pair<br/>and postprocessing]
    E --> P[Predict test cases]
```

## Results

The Dice score measures overlap between prediction and ground truth, where 1 is perfect (p. 6). The authors claim a new state of the art in 29 of 49 target structures, and results close to the best entries elsewhere (p. 6).

The table gives mean Dice for four datasets. The first three columns are cross-validation on training data. The last is the challenge test set.

| Dataset | 2D | 3D full resolution | Chosen ensemble | Test | Source |
|---|---|---|---|---|---|
| ACDC (heart) | 0.9159 | 0.9179 | 0.9227 | 0.9295 | Table F.26, p. 46 |
| Lung tumours | 0.4989 | 0.7211 | 0.7241 | 0.74 | Table F.12, p. 40 |
| LiTS (liver) | 0.7575 | 0.7914 | 0.8078 | 0.8650 | Table F.28, p. 47 |
| KiTS (kidney) | 0.8588 | 0.9035 | 0.9163 | tumour only: 0.8542 | Table F.34, p. 50 |

In our reading, 2D and 3D are nearly equal on the heart data but far apart on lung tumours.

The paper's main argument is that configuration matters more than new architecture. It gives two kinds of evidence. First, in the KiTS 2019 challenge, the top 15 entries were all variants of the 3D U-Net, yet entries using the same kind of network were spread over the whole leaderboard (p. 6, Figure 4, p. 8). nnU-Net with a plain U-Net then set a new best result on the open leaderboard (p. 8). Second, the authors compared nine versions of their own pipeline on 10 datasets. Five of them ranked first on at least one dataset, none was consistently better, and the original setup ranked first overall (pp. 9-10).

## Strengths

- The method is tested on many datasets and modalities, which is much stronger evidence than one or two datasets.
- The rules are written down, so a reader can see why a setting was chosen (Supplementary B, pp. 24-26).
- The authors released the code and pretrained models (p. 11).
- It gives researchers a fair baseline. We think this is its most useful contribution, because a new idea compared against a badly tuned U-Net can look better than it is.

## Weaknesses

These points are our judgement unless a source says otherwise.

- The KiTS analysis is observational. The teams differed in many things at once. The authors themselves report no evident relation between single settings and rank (Figure 4, p. 8), so it shows that configuration matters but not which part of it.
- The 10 Decathlon datasets were used to design the rules (p. 5), so results on them are not an independent test.
- For KiTS, the authors replaced two training masks with their own network's predictions and removed four cases they suspected were wrong (p. 49). The next page says nnU-Net was applied without manual intervention (p. 50). The data change should be kept in mind when comparing with other teams.
- We found no significance tests or confidence intervals for the leaderboard comparisons (Figure 3, p. 7).
- It is expensive. A dataset needs 10 or 20 model trainings, each taking a couple of days on one GPU (p. 52), and the default setup assumes 11 GB of GPU memory (p. 53).
- The authors note that the method was built around the Dice score and may not suit other measures (p. 12).
- One detail is stated in two ways: the two loss terms are summed (p. 17) or averaged (p. 25).

## Suggested improvements

- Run a controlled study where several architectures get the same automatic configuration and compute budget. This would test the main claim more directly than a leaderboard.
- Report the spread over repeated runs and confidence intervals on the test cases.
- Report KiTS results with the unchanged training labels next to the edited ones.
- Publish measured results for a small GPU, such as 4 or 8 GB, since many students and clinics do not have larger cards.

## Link to our work

We review nnU-Net but do not implement it. We reproduce two other papers, UNet++ and MedMNIST v2. UNet++ is an architectural change to U-Net, the kind of change nnU-Net questions. So when we compare UNet++ with U-Net, both should get the same data split, preprocessing and training settings. Otherwise a difference could come from the setup and not from the network. For MedMNIST v2, a classification benchmark, the same lesson means fixing the protocol before comparing results, and choosing settings on validation data only.
