# Credit Risk Lab

Would you replace a credit scorecard if a new model approved 206 more loans?

**I would keep the scorecard and test the challenger on a fresh cohort.** In this synthetic exercise, gradient boosting adds €2,785.64 in 12-month net present value, or €0.46 per applicant. The paired 95% interval ranges from −€4,143.07 to +€10,064.40. A higher discount rate reverses the result.

![Change in synthetic NPV](cases/strategy/chart.svg)

## Three decisions

- [Credit Strategy Simulator](cases/strategy/README.md) · Would 206 extra approvals justify a model change?
- [Credit Scorecard & Model Validation](cases/validation/README.md) · Does better ranking improve risk estimates?
- [Lending Economics & Profitability](cases/economics/README.md) · Which loans leave room for a funding shock?

## Reproducibility & Tests

The five scripts exchange local files. Run them in order from the repository root. The reference run used Python 3.12.16, NumPy 2.6.0, SciPy 1.18.1, scikit-learn 1.10.0 and Matplotlib 3.11.2. The requirements file permits other versions, which may change the results.

```bash
git clone https://github.com/TomasRGodoy-Git/credit-risk-lab.git
cd credit-risk-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -p "test_*.py" -v
python credit_lab.py
python scorecard_lab.py
python strategy_lab.py
python lending_lab.py
python segments.py
python monte_carlo_lab.py --paths 30000
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. The 32 unit tests cover the original five modules. The segment script separately checks that band values reconcile to portfolio NPV within one cent.

Each module writes a report and charts into its namesake folder. Start with `strategy_lab/Strategy.md`. For the tail risk extension, read `monte_carlo_lab/Risk.md`. The simulation pairs outcomes for shared loans across 30,000 paths per scenario.

## Scope

All 30,000 applications are synthetic. Five annual cohorts allow testing over time. Outcomes are available even for declined applications, and the final cohort has been examined before. The 12-month strategy exercise, 24-month cash-flow forecast and correlated stress simulations answer different questions. None measures performance at a financial institution.
