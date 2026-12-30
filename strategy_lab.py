"""Retrospective credit policy simulation on fully observed synthetic loans."""
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from credit_lab import np, plt, table

ROOT = Path(__file__).parent
OUT = ROOT / "strategy_lab"
LEGACY = .06 / .51
MODELS = ("Scorecard", "Boosting")
GRID = np.arange(0, 301, 5) / 1000  # 0 to 30%, half-point steps


@dataclass(frozen=True)
class Terms:
    ead: float = 1000
    interest: float = .12
    cost: float = .01
    lgd: float = .45
    discount: float = .05
    recovery_month: int = 18


def cashflows(pd, terms):
    """PD can be a probability for forecasts or a 0/1 outcome for backtesting."""
    t = terms
    start = -t.ead * (1+t.cost)
    paid = (1-pd)*t.ead*(1+t.interest)
    recovered = pd*t.ead*(1-t.lgd)
    return start, paid, recovered


def value(pd, t):
    start, paid, recovered = cashflows(pd,t)
    return start + paid/(1+t.discount) + recovered/(1+t.discount)**(t.recovery_month/12)


def break_even(t):
    return value(0,t)/(value(0,t)-value(1,t))


def load():
    with (ROOT/"scorecard_lab/points.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = np.array([int(r["ID"]) for r in rows])
    year = np.array([int(r["Cohort"]) for r in rows])
    y = np.array([int(r["Default"]) for r in rows])
    probs = np.array([[float(r[k]) for r in rows] for k in ("Card PD","Boost PD")])
    if len(set(ids))!=30000 or len(ids)!=30000 or not np.all((probs>=0)&(probs<=1)):
        raise ValueError("Check scorecard predictions")
    with (ROOT/"credit_lab/loans.csv").open(encoding="utf-8-sig") as f:
        original = {int(r["id"]):(int(r["cohort"]),int(r["default_12m"])) for r in csv.DictReader(f)}
    if any(original[i]!=(c,d) for i,c,d in zip(ids,year,y)) or not np.isin(y,[0,1]).all():
        raise ValueError("Outcome mismatch")
    return ids,year,y,probs


def optimize(p,y,t):
    # Declines contribute zero. Optimize total discounted value, not profit per approval.
    realized = value(y,t)
    curve = np.array([realized[p<=cut].sum() for cut in GRID])
    return GRID[curve.argmax()],curve


def stats(p,y,t):
    n = len(y)
    return dict(loans=n, ead=n*t.ead, defaults=int(y.sum()),
                default_rate=y.mean() if n else None, mean_pd=p.mean() if n else None,
                expected_loss=p.sum()*t.lgd*t.ead, actual_loss=y.sum()*t.lgd*t.ead,
                expected_profit=sum(cashflows(p,t)).sum(), profit=sum(cashflows(y,t)).sum(),
                expected_npv=value(p,t).sum(), npv=value(y,t).sum())


def segments(a,b):
    return {"Both approve":a&b,"Swap-in":~a&b,"Swap-out":a&~b,"Both decline":~a&~b}


def paired(delta):
    rng = np.random.default_rng(1501)
    totals = [rng.choice(delta,len(delta)).sum() for _ in range(2000)]
    return np.quantile(totals,[.025,.975])


def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True)
    t = Terms()
    ids,year,all_y,probs = load()
    valid,test = year==4,year==5
    tuned,curves = zip(*(optimize(p[valid],all_y[valid],t) for p in probs))
    write("selection.csv",[dict(cutoff=c,scorecard_npv=a,boosting_npv=b)
                            for c,a,b in zip(GRID,*curves)])
    y,ps,ids = all_y[test],probs[:,test],ids[test]
    cases = {"Legacy":(LEGACY,LEGACY),"Break-even":(break_even(t),)*2,"Tuned":tuned}
    with (ROOT/"scorecard_lab/disagreements.csv").open(encoding="utf-8-sig") as f:
        old = {int(r["ID"]):r["Approved by"] for r in csv.DictReader(f)}
    portfolios,groups,swaps,comparisons,stress = [],[],[],[],[]
    for name,cuts in cases.items():
        a,b = masks = ps<=np.array(cuts)[:,None]
        if name=="Legacy":
            reconstructed = {ids[i]:MODELS[int(b[i])] for i in np.flatnonzero(a^b)}
            if reconstructed!=old:
                raise ValueError("Scorecard disagreement mismatch")
        for model,p,mask,c in zip(MODELS,ps,masks,cuts):
            portfolios.append(dict(case=name,model=model,cutoff=c,approval=mask.mean(),
                                   **stats(p[mask],y[mask],t)))
        for segment,mask in segments(a,b).items():
            # Forecast both models on exactly the same group. Realized values assume funding.
            groups.append(dict(case=name,segment=segment,loans=int(mask.sum()),defaults=int(y[mask].sum()),
                               rate=y[mask].mean() if mask.any() else None,
                               card_el=ps[0,mask].sum()*t.ead*t.lgd,boost_el=ps[1,mask].sum()*t.ead*t.lgd,
                               funded_npv=value(y[mask],t).sum()))
            if segment.startswith("Swap"):
                for i in np.flatnonzero(mask):
                    sign = 1 if b[i] else -1
                    swaps.append(dict(case=name,id=ids[i],segment=segment,scorecard_pd=ps[0,i],
                                      boosting_pd=ps[1,i],default=y[i],delta_npv=sign*value(y[i],t)))
        change = b.astype(int)-a.astype(int)
        delta = change*value(y,t)
        np.testing.assert_allclose(delta.sum(),portfolios[-1]["npv"]-portfolios[-2]["npv"],atol=1e-7)
        np.testing.assert_allclose(delta.sum(),groups[-3]["funded_npv"]-groups[-2]["funded_npv"],atol=1e-7)
        low,high = paired(delta)
        comparisons.append(dict(case=name,change_loans=int(change.sum()),delta_npv=delta.sum(),
                                low=low,high=high,per_applicant=delta.mean()))
        for label,terms in [("Base",t),("LGD 60%",replace(t,lgd=.6)),
                            ("Discount 8%",replace(t,discount=.08)),("Recovery month 30",replace(t,recovery_month=30))]:
            cash = value(y,terms)
            stress.append(dict(case=name,scenario=label,scorecard=cash[a].sum(),boosting=cash[b].sum(),
                               delta_npv=(cash*change).sum()))
    for filename,rows in [("portfolios",portfolios),("migration",groups),("swaps",swaps),
                          ("comparison",comparisons),("stress",stress)]:
        write(filename+".csv",rows)
    chart(curves,groups,comparisons)
    report(t,portfolios,groups,comparisons,stress)


def chart(curves,groups,comparisons):
    fig,axes = plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    a,b,c = axes
    colors = ["#245581","#008675"]
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    for name,curve,color in zip(MODELS,curves,colors):
        a.plot(GRID*100,curve/1000,label=name,color=color)
        i = curve.argmax()
        a.scatter(GRID[i]*100,curve[i]/1000,color=color)
    a.set(title="01   Cut-off selection · year 4",xlabel="PD ceiling (%)",ylabel="Net present value (€k)")
    a.legend(frameon=False)
    g = groups[1:3]
    b.bar(["Swap-in","Swap-out","Net change"],[g[0]["funded_npv"],-g[1]["funded_npv"],comparisons[0]["delta_npv"]],
          color=[colors[1],"#df774a",colors[0]])
    b.axhline(0,color="grey",lw=.8)
    b.set(title="02   Legacy swaps · year 5",ylabel="Signed NPV contribution (€)")
    for i,r in enumerate(comparisons):
        c.plot([i,i],[r["low"],r["high"]],color=colors[0],lw=3)
        c.scatter(i,r["delta_npv"],s=60,color=colors[1],zorder=4)
    c.axhline(0,color="grey",ls="--")
    c.set(xticks=range(3),xticklabels=[r["case"] for r in comparisons],xlim=(-.5,2.5),
          title="03   Boosting minus scorecard",ylabel="Year 5 NPV difference · 95% interval (€)")
    fig.suptitle("Synthetic strategy comparison   /   equal €1,000 balances",fontsize=16,weight="bold")
    fig.savefig(OUT/"strategy.png",dpi=140)
    plt.close(fig)

def report(t,portfolios,groups,comparisons,stress):
    money = lambda n: f"{n:,.2f}"
    parts = ["# Credit Strategy Simulator · Champion vs. Challenger",
             "Scorecard is the champion. Boosting is the challenger. All euro amounts are synthetic.",
             "![Cut-off selection, swaps and paired uncertainty](strategy.png)",
             "## Year 5 portfolio economics",
             table(["Case","Model","Cutoff","Approved","Bad rate","Expected loss","Actual loss","Nominal profit","Expected NPV","Outcome NPV"],
                   [[r["case"],r["model"],f"{r['cutoff']:.3%}",r["loans"],f"{r['default_rate']:.2%}",
                     *[money(r[k]) for k in ("expected_loss","actual_loss","profit","expected_npv","npv")]] for r in portfolios]),
             "Legacy retains the previous decision threshold while revaluing every loan under the new cash flows. Break-even uses the common discounted threshold. Tuned maximises year 4 total outcome NPV separately on a 0–30% PD grid at 0.5 percentage point intervals. Ties favour lower cut-offs. The Year 5 sample matches the out-of-time evaluation cohort from the scorecard module.",
             "## Decision migration",
             table(["Case","Group","Count","Defaults","Rate","NPV if funded"],
                   [[r["case"],r["segment"],r["loans"],r["defaults"],f"{r['rate']:.2%}" if r["loans"] else "—",money(r["funded_npv"])] for r in groups]),
             "Swap-ins are approved only by boosting. Swap-outs are approved only by the scorecard. Incremental NPV equals funded swap-in NPV minus funded swap-out NPV. Declines contribute zero to each portfolio. Outcomes for declined loans exist only because we simulated them.",
             "## Challenger minus champion",
             table(["Case","Extra loans","NPV difference","Per applicant","95% low","95% high"],
                   [[r["case"],r["change_loans"],*[money(r[k]) for k in ("delta_npv","per_applicant","low","high")]] for r in comparisons]),
             "These are paired percentile intervals from 2,000 resamples of the 6,000 test applicants. They hold models, cut-offs and economics fixed. All include zero. The tuned comparison changes both model and threshold.",
             "## Fixed-policy sensitivity",
             table(["Case","Scenario","Scorecard NPV","Boosting NPV","Difference"],
                   [[r["case"],r["scenario"],*[money(r[k]) for k in ("scorecard","boosting","delta_npv")]] for r in stress]),
             "Each stress changes one assumption. The tuned advantage reverses under the higher discount rate. The exercise provides insufficient evidence for a champion change.",
             "## Cash flow assumptions",
             f"Each loan advances €1,000 plus €10 cost at origination. Performing loans repay €1,120 at month 12. Defaults produce only €550 at month 18. Discount rate 5% effective annual. Performing NPV €{value(0,t):.2f}, default NPV €{value(1,t):.2f}, break-even PD {break_even(t):.4%}.",
             "Expected principal loss is PD × LGD × EAD. The recovery already reflects LGD. Profit sums undiscounted flows and NPV discounts each inflow. Expected amounts weight outcomes with each model's own PD. Outcome amounts substitute synthetic default flags. No separate funding charge, capital constraint, taxes, amortisation or prepayment is modelled. Portfolio simulation only."]
    (OUT/"Strategy.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")
    print(OUT/"Strategy.md")


if __name__=="__main__":
    run()
