# Stage 4 rules, fixed on 22 Dec 2026 before any stage 4 result

Purpose: answer the review of stage 3 (missing rates, mechanisms, slopes, harder data, more candidates, miscalibrated MNAR models, uncertainty).
Seeds 10 and 11 (not used before). Up to 3,000 rows, split 50/20/30, at most 600 check rows and 600 test rows. Network and training as in stage 3.

Conditions on the six stage 3 datasets: rate 10% and rate 50% (logistic, slope 1.5, high values missing); threshold (values above the 70th percentile missing with probability 0.9, others at the
rate that gives 30% in all); low (logistic, slope -1.5: the "high values missing" model is wrong); mixed (variables alternate between high logistic, low logistic, both tails, at random, and own value plus the
next variable); weak (slope 0.25).
New, harder datasets: Dry Bean (16 variables, seven varieties), Breast cancer (30 variables), Concrete (8 variables, many zeros): base (30%, slope 1.5) and mixed.
Candidates: the seven of stage 3; nested sets of 12 and 24 add shifted and rescaled versions, other donor counts and an exact duplicate (MIWAE drawn again).
The disagreement bound B now covers every pair of candidates (stage 3 code left out not-MIWAE linear).

| Rule | Passes if |
|---|---|
| T1 usual check fails more widely | under rate 10, rate 50 and threshold its pick costs at least 5% on average, on at least 5 of 6 datasets in each |
| T2 truth-free estimate | over runs whose mechanism direction matches the model (rate 10, rate 50, threshold, weak, base), Spearman with harm at least 0.7 and median estimate/harm between 0.5 and 2 |
| T3 weighted beats random audit | at k = 30, 7 candidates: lower mean cost, and exact two-sided sign-flip test over the nine datasets p < 0.05 |
| T4 scaling | with 24 candidates, the weighted audit at k = 100 costs at most 5% on average |
| T5 audit works everywhere | at k = 100, 7 candidates, the pick is within 5% of the best in at least 90% of audits, in each condition |

"Low" is a stress test in which the truth-free estimate is expected to fail; it has no pass rule and its sign errors are reported.

## Addendum, 22 Dec 2026, before any result of seeds 12 to 14
Seeds 12, 13 and 14 were added after the results of seeds 10 and 11 were seen, to narrow the intervals. Code, conditions and rules T1 to T5 are unchanged.
The verdict on seeds 10 and 11 stands as the pre-specified one. The rules are also applied to seeds 12 to 14 alone (a replication) and to all five seeds, and all three are reported.
