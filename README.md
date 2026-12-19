# Masking picks the wrong imputer under self-masking missingness

Code and results for the paper *Masking picks the wrong imputer under self-masking missingness: a mirror identity, a truth-free harm estimate and audit-based selection* by M. Vamsi Krishna and S. Sri Harsha (submitted to *Neurocomputing*).

## What is here

| Folder | Contents |
|---|---|
| `notebooks/stage1_masked_check_colab.ipynb` | Stage 1: code check against published MIWAE/not-MIWAE results and first pass of the masked-check test (pre-registered rules R0–R3) |
| `notebooks/stage2_masked_check_colab.ipynb` | Stage 2: masked check vs truth on six UCI datasets |
| `notebooks/stage3_masked_check_colab.ipynb` | Stage 3 (main results): 7 candidate imputers, 120 runs, truth-free harm estimate and disagreement-weighted audit |
| `notebooks/full_analysis_record.ipynb` | Full record of every analysis cell, including the theory checks, finite-sample bounds, figures and the Coat and KuaiRand real-data experiments |
| `results/` | Result tables behind every number in the paper |
| `figures/` | Paper figures |

The stage notebooks run in Google Colab (a GPU speeds up stage 3). Each notebook downloads the UCI datasets it needs.

## Real data

- **Coat** (Schnabel et al., 2016): available from its authors for non-commercial research (CC BY-NC 4.0). Download it from the authors' page; it is not redistributed here.
- **KuaiRand-Pure** (Gao et al., 2022): CC BY-SA 4.0, available from the KuaiRand project page.

## Citation

If you use this code, please cite the paper (citation details will be added on publication).
