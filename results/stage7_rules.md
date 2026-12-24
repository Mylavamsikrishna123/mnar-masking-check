# Stage 7 rules: the ten datasets of Dinesh and Praveen Krishna (TCSST 8(4), 2026) - fixed 24 Dec 2026 before any stage 7 result

**Data.** Breast Cancer, Banknote, Digits, Spambase, MAGIC, Ionosphere, Phoneme (complete); Adult, Horse Colic, Credit Approval (natural gaps). Numeric predictors only; columns in which one value makes up over 90% of rows are dropped; duplicates dropped; up to 3,000 rows. Banknote, MAGIC, Breast Cancer and Adult were used in earlier stages of our study, so results are also given for the six new tables alone.
Natural gaps have no known truth. They stay missing for every model, and only values that we hid ourselves are scored.

**Design.** As stage 4: 30% per column, logistic self-masking with slope 1.5 (seeds 40-44) and MCAR (seeds 40-41), the same seven candidates, CRPS, 500 audits per run.

| Rule | Passes if |
|---|---|
| X1 | at slope 1.5 the usual check's pick costs at least 5% (mean over seeds) on at least 8 of the 10 tables |
| X2 | under MCAR its mean cost is below 5% |
| X3 | at slope 1.5 and k = 30 the weighted audit costs less than the random one, exact sign-flip over tables p < 0.05 |
| X4 | at slope 1.5 and k = 100 the weighted audit is within 5% of the best in at least 90% of audits |

This adds tables, not real non-response: the hidden values are again simulated.

**Addendum, 24 Dec, before any result was looked at.** The first run stopped on Horse Colic: one column has fewer than 30 observed training values. The donor method now uses all available donors in that case. Nothing else changed; the 8 finished runs were kept.

**Addendum 2, 24 Dec 2026.** The CPU run was stopped after 38 of 70 runs and those runs were discarded without reading their results. The study was run again in full on a T4 GPU with `notebooks/stage7_ten_datasets_T4.ipynb`: rules X1 to X4 unchanged, five seeds for MCAR as well, slopes 0.75 and 3 added without a rule (200 runs), and safe audit weights with gamma = 0.1. Before that full run, a quick test of the notebook (400 rows per table, 30 training steps, seeds 40 and 41) printed its results, rule table included. The rules had been written before it and neither they nor the design were changed after it. This file was first published together with the results, so its date rests on our own record.
