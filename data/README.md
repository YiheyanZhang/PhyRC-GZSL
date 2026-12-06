# Data sources and layout

Raw imagery is not redistributed. Obtain each dataset from its provider and follow the provider's access and usage conditions:

- **Pavia University:** [UPV/EHU Hyperspectral Remote Sensing Scenes](https://www.ehu.eus/ccwintco/index.php?title=Hyperspectral_Remote_Sensing_Scenes). Download the Pavia University image and ground truth.
- **Houston 2013:** [IEEE GRSS 2013 Data Fusion Contest](https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/). Access requires accepting the contest terms and requesting the data as directed by the provider.
- **Indian Pines:** [Purdue University Research Repository, DOI 10.4231/R7RX991C](https://doi.org/10.4231/R7RX991C). The experiments use the standard 200-band corrected image and its 16-class ground truth.

Place the prepared MAT files under `raw/` using the paths below. The included `processed/` directory contains fixed ordinal attributes indexed by class ID.

Expected paths include:

```text
raw/
├── Pavia_University/PaviaU.mat
├── Pavia_University/PaviaU_gt.mat
├── Houston/Houston.mat
├── Houston/Houston_gt.mat
├── Indian_Pines/Indian_pines_corrected.mat
├── Indian_Pines/Indian_pines_gt.mat
├── WHU-Hi-LongKou/WHU_Hi_LongKou.mat
└── WHU-Hi-LongKou/WHU_Hi_LongKou_gt.mat
```

Use the variable names in the matching configuration. The three paper benchmarks use the following names.

| Dataset | Image variable | Ground-truth variable |
| --- | --- | --- |
| Pavia University | `paviaU` | `paviaU_gt` |
| Houston 2013 | `Houstondata` | `Houstonlabel` |
| Indian Pines | `indian_pines_corrected` | `indian_pines_gt` |

The loader expects a height-by-width-by-band spectral cube and an aligned two-dimensional class map. Use class ID 0 for unlabeled pixels and the class IDs listed in the configuration for labeled pixels. The Houston file names and variable names describe the local MAT layout for the official hyperspectral image and its label map. Check these names when preparing files from the provider's download.

Additional dataset paths are declared in `../configs/*.yaml`.
