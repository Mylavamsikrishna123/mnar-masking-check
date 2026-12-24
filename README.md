# When can re-masking be trusted to choose an imputer?

Code and results for the manuscript *When can re-masking be trusted to choose an imputer? Theory, real non-response and a small audit* by M. Vamsi Krishna and S. Sri Harsha.

## What is here

| Folder | Contents |
|---|---|
| `notebooks/stage1_masked_check_colab.ipynb` | Stage 1: code check against published MIWAE/not-MIWAE results and first pass of the masked-check test (pre-registered rules R0–R3) |
| `notebooks/stage2_masked_check_colab.ipynb` | Stage 2: masked check vs truth on six UCI datasets |
| `notebooks/stage3_masked_check_colab.ipynb` | Stage 3 (main results): 7 candidate imputers, 120 runs, truth-free harm estimate and disagreement-weighted audit |
| `code/stage4.py` | Stage 4: runs with other missing rates, mechanisms, slopes, datasets and up to 24 candidates (run `python -c "import stage4; stage4.main()"` in `code/`; create `code/runs` first). Its rules, fixed beforehand, are in `results/stage4_rules.md` |
| `code/more.py` | Three further seeds of every stage 4 setting (210 runs in all) |
| `code/ablate.py`, `code/sens.py`, `code/run_authors_code.py` | Comparison with the not-MIWAE authors' public code: which set-up difference matters, and whether the paper's results depend on it |
| `code/validate.py` | Checks of the MIWAE and not-MIWAE code against published RMSE and exact truth |
| `notebooks/stage4_analysis.ipynb` | Significance tests, confidence intervals, stage 4 verdict and Figure 3 |
| `notebooks/stage5_analysis.ipynb` | Stage 5: categorical columns of six UCI tables, and NHANES heights and weights that respondents could not report but had measured. Its rules, fixed beforehand, are in `results/stage5_rules.md`; rules U2 and U3 failed |
| `code/stage6.py`, `notebooks/stage6_analysis.ipynb` | Stage 6: nine imputers, including MIWAE and not-MIWAE, on six NHANES variables with real non-response (reads the XPT files from `../nhanes`). Rules in `results/stage6_rules.md`; V1 and V3 failed: the usual check was adequate on five of the six variables |
| `notebooks/stage7_ten_datasets_T4.ipynb` | Stage 7: the main test on the ten tables of Dinesh and Praveen Krishna (TCSST 8(4), 2026), 200 runs on a T4 GPU. All four rules passed. Rules, and what was seen before the full run, are in `results/stage7_rules.md`; raw runs in `results/stage7_raw_runs.zip` |
| `notebooks/stage8_analysis.ipynb` | Recomputation of the stage 7 rules, and stage 8: a formula for when the usual check is safe. Rule Y2 passed; Y1 and Y3 failed (`results/stage8_rules.md`) |
| `notebooks/full_analysis_record.ipynb` | Record of the analysis cells up to stage 3, including the theory checks, finite-sample bounds, figures and the Coat and KuaiRand real-data experiments |
| `results/` | Result tables behind every number in the paper |
| `figures/` | Paper figures |

The stage notebooks run in Google Colab (a GPU speeds up stage 3). Each notebook downloads the UCI datasets it needs.

## Real data

- **Coat** (Schnabel et al., 2016): available from its authors for non-commercial research (CC BY-NC 4.0). Download it from the authors' page; it is not redistributed here.
- **KuaiRand-Pure** (Gao et al., 2022): CC BY-SA 4.0, available from the KuaiRand project page.
- **NHANES 1999-2018** (CDC/NCHS): public use files DEMO, BMX, WHQ, DIQ, GHB, TRIGLY and BPX, from https://wwwn.cdc.gov/nchs/nhanes/; not redistributed here.

## Citation

If you use this code, please cite the paper (citation details will be added on publication).

## Known issue in stage 3

The stage 3 notebook computes the disagreement bound over six of its seven candidates (not-MIWAE linear is left out). The loss spread exceeded that bound in 16 of 492,607 cells. Stage 4 uses all candidates.
