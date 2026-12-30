# Credit Risk Lab

**End-to-End Retail Credit Risk Validation, Strategy, Lending Economics, and Portfolio Tail Risk**

---

## Executive Summary

In retail lending, marginal improvements in statistical discrimination rarely justify replacing a production model on their own. **Credit Risk Lab** is an end-to-end, fully reproducible quantitative framework built on 30,000 synthetic consumer loans across five annual cohorts to evaluate a classic champion/challenger decision: **Additive WoE Scorecard (Champion) vs. Gradient Boosting (Challenger)**.

**Key Finding:** Although Gradient Boosting achieves a slightly higher out-of-time AUC (`0.8764` vs. `0.8745`) and generates `+206` additional approvals (`+€2,785.64` in 12-month tuned outcome NPV), the paired 95% bootstrap confidence interval includes zero (`[-€4,143.07, +€10,064.40]`). When evaluated under full 24-month amortising cash flows, funding costs, and 30,000 paired Monte Carlo stress worlds, the challenger's advantage disappears or reverses—exhibiting higher tail risk under downturn and severe stress scenarios. **Recommendation: Retain the Scorecard champion in production.**

---

## Architecture & Modules

The repository connects five analytical stages in a single deterministic pipeline:

| Stage | Module | Core Focus | Key Outputs |
|---|---|---|---|
| **1. Model Validation** | `credit_lab.py` | Out-of-time validation (Y1–Y5), calibration (Platt scaling), and exact interventional Shapley explanations | `credit_lab/Validation.md`, `validation.png` |
| **2. Scorecard & Drift** | `scorecard_lab.py` | Monotone WoE binning, Information Value (IV), 600/20 PDO scaling, and out-of-time PSI monitoring | `scorecard_lab/Validation.md`, `comparison.png` |
| **3. Credit Strategy** | `strategy_lab.py` | Cut-off optimisation (Y4), swap-in/swap-out migration, paired bootstrap uncertainty, and sensitivity stresses | `strategy_lab/Strategy.md`, `strategy.png` |
| **4. Lending Economics** | `lending_lab.py` | 24-month amortisation, CPR prepayment, recovery lag, 80% debt funding, equity NPV, and zero-NPV pricing | `lending_lab/Economics.md`, `monthly.png` |
| **5. Portfolio Tail Risk** | `monte_carlo_lab.py` | 30,000 paired worlds via Gaussian one-factor copula, 99% VaR, 99% Expected Shortfall, and downside NPV | `monte_carlo_lab/Risk.md`, `risk.png` |

---

## Verified Results Summary (Year 5 Out-of-Time Cohort)

### 1. Model Discrimination & Stability (`scorecard_lab.py`)

| Model | AUC | Gini | KS | Brier Score | Log Loss | PSI (Year 5) |
|---|---:|---:|---:|---:|---:|---:|
| **Scorecard (Champion)** | 0.87453 | 0.74907 | 0.59189 | 0.07875 | 0.26591 | 0.07297 |
| **Gradient Boosting (Challenger)** | 0.87643 | 0.75286 | 0.59810 | 0.07787 | 0.26375 | 0.06881 |

* **Paired Log-Loss Test:** Scorecard minus Boosting is `+0.002156`, with a 95% bootstrap interval of `[-0.001681, 0.005700]` (not statistically conclusive).

### 2. Credit Strategy & Cut-Off Optimisation (`strategy_lab.py`)

| Strategy (Tuned on Year 4) | PD Cut-Off | Approved Loans | Bad Rate | Expected Loss (€) | Outcome NPV (€) |
|---|---:|---:|---:|---:|---:|
| **Scorecard** | 11.500% | 3,996 | 3.45% | 65,591.83 | 149,783.63 |
| **Gradient Boosting** | 11.000% | 4,202 | 3.66% | 74,016.43 | 152,569.27 |
| **Difference (Challenger − Champion)** | — | **+206** | **+0.21 pp** | **+8,424.60** | **+2,785.64** |

* **Bootstrap Uncertainty (95% CI):** `[-€4,143.07, +€10,064.40]`.
* **Stress Reversal:** Under an 8% discount rate stress, the tuned advantage reverses to `-€3,182.40` against Boosting.

### 3. Monthly Lending Economics (`lending_lab.py`)

Evaluating the fixed Year 5 tuned pools under €1,000 24-month amortising loans (12% nominal coupon, 10% CPR, 45% LGD, 6-month recovery lag, 80% debt funding at 4%, 10% equity hurdle):

| Approved Pool | Loans | Lifetime PD | Equity NPV (€) | NPV per Loan (€) | Zero-NPV Coupon |
|---|---:|---:|---:|---:|---:|
| **Scorecard** | 3,996 | 6.722% | 106,497.63 | 26.65 | 9.122% |
| **Gradient Boosting** | 4,202 | 7.233% | 106,216.69 | 25.28 | 9.265% |

* Under the hidden simulator's true PDs (audit check), both portfolios deliver virtually identical Equity NPV (`€108,464.39` vs. `€108,518.40`, a difference of `+€54.02`).

### 4. Monte Carlo Tail Risk (`monte_carlo_lab.py`)

Across 30,000 paired worlds per scenario (latent correlation `rho = 0.12` in Base, `rho = 0.25` in Severe), the larger Boosting pool exhibits higher probability of negative equity NPV and higher 99% Expected Shortfall per €1,000 lent across all correlated stress regimes.

---

## Reproducibility & Tests

### Installation

```bash
git clone https://github.com/TomasRGodoy-Git/credit-risk-lab.git
cd credit-risk-lab
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python credit_lab.py
python scorecard_lab.py
python strategy_lab.py
python lending_lab.py
python monte_carlo_lab.py --paths 30000
```

### Run Unit Tests (32 Tests)

```bash
python -m unittest discover -p "test_*.py" -v
```

---

## Data & Limitations

* **100% Synthetic Data:** All 30,000 loan applications, default outcomes, and economic parameters are synthetically generated using fixed random seeds for reproducibility. No proprietary banking data, real customer records, or internal corporate policies are used.
* **Modelling Simplifications:** Outcomes for declined applicants are observable by construction (no reject inference required). Constant default hazards beyond month 12, uniform €1,000 balances, and a single systemic factor simplify real-world portfolio dynamics.
