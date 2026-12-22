# Stage 5 rules, fixed on 22 Dec 2026 before any stage 5 result

Seen before writing: only the numbers of adults per NHANES round and how many had no self-reported weight. No measured value of a non-reporter was looked at.

## A. Categorical variables (Brier score, a kernel score)
Six tables with categorical columns (Adult, Mushroom, Bank marketing, German credit, Nursery, Car evaluation), up to 4,000 rows, split 50/20/30, five seeds. Each categorical column loses 30% of its values with probability logistic in a random standardised score of its category, slope 0, 1 or 2; numeric columns stay as covariates.
Candidates: gradient boosting that ignores the mechanism; the same with probabilities tilted by exp(slope x score) for slopes -1.5, 0.5, 1.5 and 3 (the true slope is never among them); a flattened version; marginal frequencies.
| Rule | Passes if |
|---|---|
| U1 | at slope 2 the usual check's pick has at least 5% higher Brier score than the best candidate, on at least 5 of 6 tables |
| U2 | over the MNAR runs, truth-free estimate (tilt 1.5 against no tilt) and harm: Spearman at least 0.7, median ratio 0.5 to 2 |
| U3 | at k = 30 the weighted audit costs less than the random one, exact sign-flip over tables p < 0.05 |
| U4 | at k = 100 the weighted audit is within 5% of the best in at least 90% of audits |

## B. Real non-response with recovered values (NHANES 1999 to 2018)
Adults 20 and over who did not know or refused to give their weight (or height) but were then measured. The measured value is treated as seen for those who reported one and as missing for those who did not. Covariates: age, sex, ethnicity, survey round, and measured height (for weight) or weight (for height).
Candidates: one normal per sex; 30 nearest donors; a linear model with imputations shifted by -0.5, -0.25, 0, 0.25 and 0.5 residual SDs, both sexes modelled together with interactions.
| Rule | Passes if |
|---|---|
| N1 | the usual check's pick costs at least 5% for at least one of the two variables |
| N2 | 100 randomly revealed values give a pick within 5% of the best in at least 90% of audits, for both variables |
Whatever comes out is reported. If non-response is close to random, N1 should fail, and that is a result.
