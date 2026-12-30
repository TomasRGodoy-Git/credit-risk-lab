# Credit Strategy Simulator

## Would 206 extra approvals justify a model change?

**Keep the scorecard as the benchmark.** The challenger adds €0.46 per application. Its 95% interval includes a loss, so I would test it on a fresh cohort before recommending a switch.

![Incremental NPV · 12 months](chart.svg)


## How the decision changes

Each model uses the cut-off that maximised year-four outcome net present value (NPV) on a 0–30% grid in half-point steps. The test covers 6,000 synthetic applications in year five.

| Policy | PD ceiling | Approved | Approval rate | Default rate | Expected loss | Outcome NPV |
|---|---:|---:|---:|---:|---:|---:|
| Scorecard | 11.5% | 3,996 | 66.60% | 3.45% | €65,591.83 | €149,783.63 |
| Boosting | 11.0% | 4,202 | 70.03% | 3.66% | €74,016.43 | €152,569.27 |

Both approve 3,861. Boosting adds 341 loans worth €1,547.94 and excludes 135 worth −€1,237.69. Rounding accounts for one cent. Both decline 1,663.

## What could overturn the decision?

At origination the lender advances €1,000 and spends €10. It receives €1,120 at month 12 or recovers €550 at month 18 after default. At a 5% annual discount rate, break-even probability of default (PD) is 10.2014%. Expected loss equals model PD × 45% loss given default × €1,000 exposure. Outcome NPV uses simulated repayment flags.

Across 2,000 paired applicant resamples, the 95% interval runs from −€4,143.07 to +€10,064.40. It holds fitted models and thresholds fixed. Changing both model and threshold prevents attribution to the model alone. Synthetic outcomes are available even for declines.

## Reproduce the results

Follow the [installation, run order and tests](../../README.md#reproducibility--tests) from the repository root. Run through `strategy_lab.py`. In `portfolios.csv`, loans counts approvals and default_rate uses approved loans as the denominator. See `strategy_lab/Strategy.md` for all policies.
