"""Expected monthly cash flows and risk-based pricing on synthetic credit portfolios."""
from dataclasses import dataclass, replace
import math
import csv
from strategy_lab import load, ROOT, MODELS
from credit_lab import np, plt, table

OUT = ROOT / "lending_lab"


@dataclass(frozen=True)
class Contract:
    amount: float = 1000
    months: int = 24
    coupon: float = .12       # annual nominal, monthly payments
    cpr: float = .10          # annual conditional prepayment rate
    lgd: float = .45
    lag: int = 6              # months after default
    debt_share: float = .80
    funding: float = .04      # annual nominal
    hurdle: float = .10       # annual effective equity return
    upfront: float = .01
    servicing: float = .50    # euros per active loan-month

    def __post_init__(self):
        if (not all(math.isfinite(v) and v>=0 for v in vars(self).values())
                or type(self.months)!=int or self.months<12 or type(self.lag)!=int
                or self.amount==0 or max(self.cpr,self.lgd,self.debt_share)>1):
            raise ValueError("Check amounts, rates and timing. Term must be at least 12 months.")


def annuity(amount, annual, months):
    r = annual/12
    return amount/months if r==0 else amount*r / -math.expm1(-months*math.log1p(r))


def hazards(pd12,cpr):
    """Match cumulative 12-month default incidence in the presence of prepayment."""
    pd12 = np.atleast_1d(np.asarray(pd12,dtype=float))
    if pd12.ndim!=1 or not pd12.size or not np.all((pd12>=0)&(pd12<=1)) or not 0<=cpr<=1:
        raise ValueError("Expected finite probabilities between zero and one")
    smm = 1-(1-cpr)**(1/12)
    lo,hi = np.zeros_like(pd12),np.ones_like(pd12)
    for _ in range(52):
        h = (lo+hi)/2
        q = (1-h)*(1-smm)
        incidence = h*sum(q**m for m in range(12))
        lo,hi = np.where(incidence<pd12,h,lo),np.where(incidence<pd12,hi,h)
    return np.where(pd12==0,0,np.where(pd12==1,1,(lo+hi)/2)), smm


def survival(pd12,t):
    h,smm = hazards(pd12,t.cpr)
    active = np.ones_like(h)
    rows = []
    for m in range(1,t.months+1):
        default = active*h
        paying = active-default
        prepay = paying*smm if m<t.months else np.zeros_like(h)
        mature = paying if m==t.months else np.zeros_like(h)
        end = paying-prepay-mature
        rows.append([a.sum() for a in (active,default,prepay,mature,end)])
        active = end
    counts = np.array(rows)
    np.testing.assert_allclose(counts[:12,1].sum(),np.sum(pd12),atol=1e-8)
    np.testing.assert_allclose(counts[:,1:4].sum(),len(h),atol=1e-8)
    return counts


def schedule(counts,t):
    """Counts are expected loan numbers. Contract balances are per surviving loan."""
    n = counts[0,0]
    payment = annuity(t.amount,t.coupon,t.months)
    balance = t.amount
    pending = np.zeros(t.months+t.lag+1)
    rows = []
    cum = np.zeros(3)
    for m in range(len(pending)):
        active,default,prepay,mature,end = counts[m-1] if 1<=m<=t.months else np.zeros(5)
        opening = balance
        interest = principal = 0.
        if 1<=m<=t.months:
            interest = balance*t.coupon/12
            principal = balance if m==t.months else payment-interest
            balance -= principal
        paying = active-default
        scheduled = paying*principal
        early = prepay*balance
        loss_exposure = default*opening
        if m<=t.months:
            pending[m+t.lag] += loss_exposure*(1-t.lgd)
        issued = n*t.amount if m==0 else 0
        debt_draw = issued*t.debt_share
        # The funding line is paid down even on default. Equity bridges recovery delays.
        debt_repaid = t.debt_share*(scheduled+early+loss_exposure)
        funding_cost = active*opening*t.debt_share*t.funding/12
        expenses = issued*t.upfront+active*t.servicing
        asset_cf = -issued-expenses+scheduled+paying*interest+early+pending[m]
        equity_cf = asset_cf+debt_draw-debt_repaid-funding_cost
        pv = equity_cf/(1+t.hurdle)**(m/12)
        cum += [default,prepay,mature]
        rows.append(dict(month=m,active_start=active,defaults=default,prepaid=prepay,matured=mature,
                         active_end=end if m else n,default_share=cum[0]/n,prepaid_share=cum[1]/n,
                         matured_share=cum[2]/n,contract_open=opening if m else 0,
                         contract_payment=principal+interest,contract_close=balance,
                         disbursed=issued,interest=paying*interest,scheduled_principal=scheduled,
                         early_principal=early,default_exposure=loss_exposure,recovery=pending[m],
                         expenses=expenses,debt_draw=debt_draw,debt_repaid=debt_repaid,
                         funding_cost=funding_cost,asset_cf=asset_cf,equity_cf=equity_cf,pv=pv))
    return rows


def total(rows,k):
    return sum(r[k] for r in rows)


def price(counts,t,cap=.60):
    """Lowest zero-NPV coupon to numerical precision under fixed behaviour."""
    def npv(c):
        return total(schedule(counts,replace(t,coupon=c)),"pv")
    lo,hi = 0.,cap
    if npv(lo)>=0:
        return 0.
    if npv(hi)<0:
        return None
    for _ in range(40):
        mid = (lo+hi)/2
        if npv(mid)<0:
            lo = mid
        else:
            hi = mid
    return hi


def evaluate(pd12,t):
    counts = survival(pd12,t)
    rows = schedule(counts,t)
    n = counts[0,0]
    loss = total(rows,"default_exposure")*t.lgd
    profit = total(rows,"equity_cf")
    np.testing.assert_allclose(total(rows,"debt_draw"),total(rows,"debt_repaid"),atol=1e-7)
    np.testing.assert_allclose(profit,total(rows,"interest")-total(rows,"funding_cost")-
                               total(rows,"expenses")-loss,atol=1e-7)
    npv = total(rows,"pv")
    return rows,dict(loans=int(n),pd12=np.mean(pd12),lifetime_pd=rows[-1]["default_share"],
                     prepaid=rows[-1]["prepaid_share"],matured=rows[-1]["matured_share"],
                     payment=annuity(t.amount,t.coupon,t.months),interest=total(rows,"interest"),
                     loss=loss,recovery=total(rows,"recovery"),funding=total(rows,"funding_cost"),
                     expenses=total(rows,"expenses"),profit=profit,npv=npv,per_loan=npv/n,
                     break_even=price(counts,t))


def save(file,rows):
    with (OUT/file).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows,t,curve):
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    a,b,c,d = axes.flat
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
    def data(k):
        return np.array([r[k] for r in rows])
    x = data("month")
    z = slice(1,t.months+1)
    interest = data("contract_open")[z]*t.coupon/12
    a.bar(x[z],data("contract_payment")[z]-interest,label="Principal",color="#216684")
    a.bar(x[z],interest,bottom=data("contract_payment")[z]-interest,label="Interest",color="#e89543")
    a.set(title="01   Contractual instalment if performing",ylabel="Euros",xlabel="Month")
    a.legend(frameon=True,ncol=2,loc="lower center",facecolor="white",framealpha=1)
    b.stackplot(x,100*data("active_end"),100*data("prepaid_share"),100*data("default_share"),100*data("matured_share"),
                labels=["Active","Prepaid","Default","Matured"],colors=["#216684","#24a28d","#de7554","#ccd5de"])
    b.set(title="02   Expected loan status at month end",ylabel="Probability (%)",xlabel="Month",xlim=(0,t.months),ylim=(0,100))
    b.legend(fontsize=8,ncol=2,loc="lower left",framealpha=1)
    c.plot(x,np.cumsum(data("equity_cf")),label="Undiscounted",color="#216684")
    c.plot(x,np.cumsum(data("pv")),label="Discounted",color="#e47535")
    c.axhline(0,color="grey",ls="--")
    c.set(title="03   Cumulative equity cash flow",xlabel="Month",ylabel="Euros")
    c.legend(frameon=False)
    for key,color in [("Example","#216684"),("Scorecard","#e47535"),("Boosting","#008675")]:
        d.plot([r["coupon"]*100 for r in curve],[r[key] for r in curve],label=key,color=color)
    d.axhline(0,color="grey",ls="--")
    d.set(title="04   Price sensitivity at fixed borrower risk",xlabel="Annual nominal rate (%)",ylabel="NPV per loan (€)")
    d.legend(frameon=False)
    fig.suptitle("Synthetic lending lab   /   loan 28319 and two approved pools",fontsize=16,weight="bold")
    fig.savefig(OUT/"monthly.png",dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    t = Contract()
    ids,year,_,probs = load()
    with (ROOT/"strategy_lab/portfolios.csv").open(encoding="utf-8-sig") as f:
        selected = {r["model"]:r for r in csv.DictReader(f) if r["case"]=="Tuned"}
    pools = {"Example":probs[1,ids==28319]}
    masks = {}
    for model,p in zip(MODELS,probs):
        masks[model] = (year==5)&(p<=float(selected[model]["cutoff"]))
        pools[model] = p[masks[model]]
        if len(pools[model])!=int(selected[model]["loans"]):
            raise ValueError("Check strategy module tuned portfolios")
    scenarios = {"Base":t,"No prepayment":replace(t,cpr=0),"CPR 25%":replace(t,cpr=.25),
                 "Recovery lag 12m":replace(t,lag=12),"Funding 6%":replace(t,funding=.06),
                 "LGD 60%":replace(t,lgd=.60),"Term 36m":replace(t,months=36)}
    results,example = [],None
    for name,p in pools.items():
        for label,terms in scenarios.items():
            rows,stats = evaluate(p,terms)
            results.append(dict(pool=name,scenario=label,**stats))
            if label=="Base":
                save(name+".csv",rows)
                if name=="Example":
                    example=rows
    save("economics.csv",results)
    curve = [dict(coupon=c) for c in np.linspace(0,.30,61)]
    for name,p in pools.items():
        counts = survival(p,t)
        for row in curve:
            row[name] = total(schedule(counts,replace(t,coupon=row["coupon"])),"pv")/len(p)
    save("pricing.csv",curve)
    plot(example,t,curve)
    # Freeze all decisions before reading the simulator's hidden probabilities.
    with (ROOT/"credit_lab/loans.csv").open(encoding="utf-8-sig") as f:
        audit = {int(r["id"]):float(r["simulator_pd_audit_only"]) for r in csv.DictReader(f)}
    cross = []
    for source,risk in zip((*MODELS,"Simulator audit"),(*probs,np.array([audit[i] for i in ids]))):
        values = {k:total(schedule(survival(risk[m],t),t),"pv") for k,m in masks.items()}
        cross.append(dict(source=source,**values,delta=values["Boosting"]-values["Scorecard"]))
    save("cross_check.csv",cross)
    report(results,example,cross,t)


def report(results,rows,cross,t):
    base = [r for r in results if r["scenario"]=="Base"]
    def rate(x):
        return "Outside search" if x is None else f"{x:.3%}"
    def euro(x):
        return f"{x:,.2f}"
    summary = table(["Pool","Loans","PD 12m","Lifetime PD","Loss","Funding","Profit","Equity NPV","NPV per loan","Zero-NPV coupon"],
                    [[r["pool"],r["loans"],rate(r["pd12"]),rate(r["lifetime_pd"]),
                      *[euro(r[k]) for k in ("loss","funding","profit","npv","per_loan")],rate(r["break_even"])] for r in base])
    comp = table(["Shared PD source","Scorecard approvals","Boosting approvals","Boosting minus scorecard"],
                 [[r["source"],*[euro(r[k]) for k in (*MODELS,"delta")]] for r in cross])
    stress = table(["Scenario","Lifetime PD","Expected profit","Equity NPV","Break-even"],
                   [[r["scenario"],rate(r["lifetime_pd"]),euro(r["profit"]),euro(r["npv"]),rate(r["break_even"])]
                    for r in results if r["pool"]=="Example"])
    report = f"""# Monthly lending economics

Synthetic scenarios only. Amounts in euros. These are forecasts. The baseline validation module generated only a 12-month default flag, with no observed monthly event times or recoveries.

![Monthly charts](monthly.png)

## Base economics

{summary}

Loan 28319 is a separate illustration using its boosting PD. It is outside both tuned pools. The other rows retain the Year 5 tuned approvals from the strategy module and use each model's own probabilities.

## Compare identical risk assumptions

{comp}

Each row applies one set of probabilities to both fixed pools. The hidden simulator PDs enter only after selection. Even the simulator row extrapolates beyond year one. The sign of the comparison can depend on the PD source.

## Monthly mechanics

Each loan starts at €{t.amount:,.0f} over {t.months} months at {t.coupon:.1%} nominal annual interest. A surviving loan pays €{base[0]['payment']:.4f} monthly. Defaults happen before payment. Survivors pay interest and principal, then may prepay the remaining balance at {t.cpr:.0%} annual CPR. Final payers mature. The constant default hazard reproduces each 12-month PD after allowing for prepayment and stays constant thereafter.

LGD is {t.lgd:.0%} of opening principal at default. Recoveries arrive {t.lag} months later. The lender advances principal plus {t.upfront:.0%} cost, borrows {t.debt_share:.0%} of principal at {t.funding:.0%} nominal, and pays €{t.servicing:.2f} per active loan-month. Debt tracks performing principal and is repaid on default. Equity therefore finances the recovery delay. Discount equity flows at {t.hurdle:.0%} effective annually.

## Loan 28319 sensitivity

{stress}

The zero-NPV annual nominal coupon is found by bisection between 0% and 60%. Risk and prepayment do not respond to price. For CPR stresses the default hazard is recalibrated to hold year-one PD fixed. Changing timing or funding changes the economics relative to the 12-month strategy module. No taxes, capital rules or borrower demand are modelled.

## Reading the CSVs

Example.csv and the two model schedules cover month zero through the recovery tail. Contract columns refer to one performing loan. Cash flows and counts are probability-weighted totals. Status shares are cumulative. Economics.csv contains the sensitivity runs, pricing.csv the fixed-risk coupon grid and cross_check.csv the common-risk comparison.
"""
    (OUT/"Economics.md").write_text(report,encoding="utf8")
    print(summary,comp,sep="\n")


if __name__=="__main__":
    main()
