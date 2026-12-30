# Lending Economics & Profitability

## Which loans leave room for a funding shock?

**Review pricing in the highest approved risk band.** A flat 12% coupon leaves little margin there. Test take-up and affordability before changing prices.

![Scorecard equity NPV per loan](chart.svg)


## From approvals to cash flows

Keep the year-five pools fixed. Each €1,000 loan amortises over 24 months. Annual prepayment is 10%, debt funds 80% at 4%, and equity requires 10%. Monthly default probability applies to surviving accounts. Loss given default is 45% of outstanding exposure at default, with recovery after six months. Equity NPV discounts net cash flows after debt service. The break-even coupon sets it to zero.

| Pool | Lifetime PD | Expected loss | Equity NPV | Break-even coupon | NPV at 6% funding |
|---|---:|---:|---:|---:|---:|
| Scorecard | 6.722% | €68,763 | €106,497.63 | 9.122% | €47,448 |
| Boosting | 7.233% | €77,670 | €106,216.69 | 9.265% | €44,231 |

| Modelled 12-month PD | Scorecard loans | NPV per loan | Boosting loans | NPV per loan |
|---|---:|---:|---:|---:|
| Below 3% | 2,107 | €38.13 | 1,941 | €35.70 |
| 3% to below 6% | 1,024 | €23.36 | 1,410 | €23.66 |
| 6% to policy ceiling | 865 | €2.59 | 851 | €4.20 |

Each model defines its own bands. Their borrowers differ. Applying the same hidden simulator PDs to both portfolios leaves only €54.02 in favour of boosting. This forecast extrapolates hazards beyond observed year-one flags. The strategy case uses a different contract and realised synthetic outcomes.

## Tail risk extension

In 30,000 paired simulations per scenario, the probability of negative equity NPV rises from 4.77% to 12.87% for the scorecard and from 5.87% to 15.38% for boosting under downturn conditions. The downturn multiplies default odds by 1.5. A single shared factor and fixed loss severity limit what these stresses can tell us about real portfolios.

## Reproduce the results

Follow the [installation, run order and tests](../../README.md#reproducibility--tests) from the repository root. Run through `lending_lab.py`, then `python segments.py` for the table and `python monte_carlo_lab.py --paths 30000` for tail risk. In `economics.csv`, loss is expected principal loss and per_loan is equity NPV divided by approvals.
