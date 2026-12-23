# Stage 6 rules: deep and standard imputers on real non-response (fixed 23 Dec 2026, before any stage 6 result)

Seen before writing: how many people answered, did not know or refused, and that lab and exam files exist. No measured value was compared between people who knew and people who did not, for the four new variables. For height and weight the result with simple candidates (stage 5B) was already known.

**Data.** NHANES. (a) Adults 20+ who were asked the diabetes questions (2005-08, 2011-18): last HbA1c, last systolic and diastolic blood pressure. (b) The same people in the fasting subsample: last LDL cholesterol. (c) Adults 20+ in 1999-2018: height and weight. A measured value counts as observed if the person gave a number for it, and as missing if the person did not know, refused or (LDL) had never heard of it. The survey's measurement is the truth throughout. People without the measurement are left out. Covariates: age, sex, ethnicity, survey round, BMI and waist (a, b; mean-filled).

**Candidates (9).** MICE, MICE +0.5 SD, MICE -0.5 SD, 30 donors, CCMV, MIWAE, not-MIWAE with high values missing, with low values missing, and linear. Settings as in stages 3 and 4. 5 seeds.

**Usual check.** Models fitted without 30% of rows; in those rows all answered cells of one variable at a time are hidden and imputed. **Truth.** All really missing cells. Selection is per variable.

| Rule | Passes if |
|---|---|
| V1 | the usual check's pick costs at least 5% (mean over seeds) for at least 2 of the 4 new variables |
| V2 | an audit of 100 random missing values gives a pick within 5% of the best in at least 90% of audits, averaged over the 4 new variables |
| V3 | averaged over the 4 new variables, an audit of 30 random values costs less than the usual check |

Everything is reported, whichever way it falls. Height and weight are reported separately, as a repeat with deep models.
