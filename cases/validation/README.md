# Credit Scorecard & Model Validation

## Does better ranking improve risk estimates?

**Validate calibration before changing policy.** Boosting ranks applicants slightly better, yet both models overestimate the average default rate. Review calibration near the approval boundary on fresh data.

![Year-five default probability (%)](chart.svg)


## Design

Years one and two supply 12,000 synthetic training observations. The scorecard groups inputs into monotonic bins, measures separation with Information Value and fits logistic regression on Weight of Evidence. The point scale uses 20 points per doubling of odds. The baseline lab also tests logistic calibration of boosting on year three. Year four supports selection. Year five is a retrospective out-of-time comparison of 6,000 previously examined records.

| Model | AUC | Gini | KS | Brier | Log loss | PSI |
|---|---:|---:|---:|---:|---:|---:|
| Scorecard | 0.87453 | 0.74907 | 0.59189 | 0.07875 | 0.26591 | 0.07297 |
| Boosting | 0.87643 | 0.75286 | 0.59810 | 0.07787 | 0.26375 | 0.06881 |

Higher AUC, Gini and KS indicate better separation. Lower Brier and log loss favour more accurate probabilities. The paired 95% interval for scorecard minus boosting log loss spans −0.001681 to +0.005700. Population Stability Index (PSI) tracks distribution shifts against training. Changes in the applicant mix alone cannot establish deteriorating performance.

## Data dictionary

In `loans.csv`, id identifies a synthetic application and cohort its year. Inputs cover debt service and utilisation ratios, prior arrears, years of history, recent enquiries and months of liquid reserves. default_12m flags default within a year. The simulator probability is reserved for audit. In `points.csv`, Base plus feature points gives Total. Card PD and Boost PD are predicted probabilities. Score contributions explain the additive model. Shapley contributions in the baseline are descriptive, with no causal interpretation.

## Reproduce the results

Follow the [installation, run order and tests](../../README.md#reproducibility--tests) from the repository root. Run through `scorecard_lab.py` and open `scorecard_lab/Validation.md`.
