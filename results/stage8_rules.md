# Stage 8 rules: a formula for when the usual check can be trusted (written 24 Dec 2026, before any gap was computed on the ten tables)

**Formula.** Let an ignorable normal model predict N(0,1) (standardised) where the truth for missing values is N(g, s^2). With t = sqrt(1+s^2), the extra CRPS of the ignorable model relative to the correct one is
C(g,s) = [ g(2Phi(g/t)-1) + 2 t phi(g/t) - (1+s)/sqrt(pi) ] / ( s/sqrt(pi) ), about g^2/2 when s = 1 and g is small. So the cost stays below 5% while |g| < about 0.32.

**How it arose.** After the event: it was noticed that g^2/2 matches the NHANES costs already known (height gap 0.59, cost 17.3%). NHANES is therefore not a test. The costs per table of the T4 study (stage 7) were also known; its gaps, and its costs per variable, were not.

**Test.** The 200 stage 7 runs. For each variable, g and s are the mean and SD of (truth - mean of MICE draws)/(SD of MICE draws) over the missing test cells; the actual cost is that of the usual check's pick against the best candidate on that variable. Unit: variable by condition, averaged over seeds; at least 50 cells per run.

| Rule | Passes if |
|---|---|
| Y1 | Spearman correlation of C(g,s) with the actual cost at least 0.8 |
| Y2 | among units with actual cost of at least 5%, median ratio C/actual between 0.5 and 2 |
| Y3 | from 100 revealed values, "C above 5%" agrees with "actual cost above 5%" with balanced accuracy at least 80% |
