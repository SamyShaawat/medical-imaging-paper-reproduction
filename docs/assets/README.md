# Images in this folder

The scripts in `scripts/make_visuals.py` make these files from the datasets. The code licence of this repository does not cover the dataset images; they keep the licences below. Licence pages were checked on 2026-12-25.

| File | Images from | What was changed |
|---|---|---|
| `samples.png`, top row | DermaMNIST, training split | enlarged without smoothing, class names added |
| `samples.png`, bottom row | BBBC038v1, training split | cropped to a square, mask outlines added |
| `learning.gif` | BBBC038v1, one validation image | cropped to a square, shown beside the true and predicted masks |
| `predictions.png` | BBBC038v1, three test images | cropped to a square, shown beside the true and predicted masks |

## DermaMNIST (from HAM10000): CC BY-NC 4.0, non-commercial use only

- MedMNIST states that its datasets are CC BY 4.0, "except DermaMNIST under Creative Commons Attribution-NonCommercial 4.0 International": <https://medmnist.com/>
- The HAM10000 collection on the ISIC Archive states "Data is provided under the CC BY-NC 4.0 license": <https://api.isic-archive.com/collections/212/>
- Licence text: <https://creativecommons.org/licenses/by-nc/4.0/>

Attribution:

- Tschandl, P., Rosendahl, C. and Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data 5, 180161 (2018). <https://doi.org/10.1038/sdata.2018.161>
- Yang, J. et al. MedMNIST v2. Scientific Data 10, 41 (2023). <https://arxiv.org/abs/2110.14795>

## BBBC038v1 (nuclei): CC0

- The Broad Bioimage Benchmark Collection page states "Copyright: CC0": <https://bbbc.broadinstitute.org/BBBC038>

Citation recommended on that page: "We used image set BBBC038v1, available from the Broad Bioimage Benchmark Collection" (Caicedo et al., Nature Methods, 2019, <https://doi.org/10.1038/s41592-019-0612-7>).
