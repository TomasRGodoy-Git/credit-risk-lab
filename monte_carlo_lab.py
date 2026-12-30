"""Paired lifetime Monte Carlo risk simulations on fixed synthetic portfolios."""
import argparse
import csv
from dataclasses import dataclass, replace
import math
import lending_lab as lab
from credit_lab import np, plt, table
from scipy.special import ndtr

OUT = lab.ROOT / "monte_carlo_lab"
SEED = 1601
BASE = lab.Contract()


@dataclass(frozen=True)
class Scenario:
    name: str
    rho: float = .12       # correlation of latent default-time drivers
    odds: float = 1.0      # multiplier on 12-month default odds
    terms: lab.Contract = BASE


SCENARIOS = [
    Scenario("Independent",rho=0),
    Scenario("Base"),
    Scenario("Funding",terms=replace(BASE,funding=.06)),
    Scenario("Downturn",odds=1.5),
    Scenario("Severe",rho=.25,odds=2,terms=replace(BASE,funding=.06,lgd=.60,lag=12)),
]


def portfolios():
    ids,year,_,pred = lab.load()
    with (lab.ROOT/"strategy_lab/portfolios.csv").open(encoding="utf-8-sig") as f:
        selected = {r["model"]:r for r in csv.DictReader(f) if r["case"]=="Tuned"}
    masks = []
    for model,p in zip(lab.MODELS,pred):
        mask = (year==5)&(p<=float(selected[model]["cutoff"]))
        if mask.sum()!=int(selected[model]["loans"]):
            raise ValueError("Approval counts changed")
        masks.append(mask)
    union = masks[0]|masks[1]
    # Use the known simulator PD only after fixing both approval strategies.
    with (lab.ROOT/"credit_lab/loans.csv").open(encoding="utf-8-sig") as f:
        truth = {int(r["id"]):float(r["simulator_pd_audit_only"]) for r in csv.DictReader(f)}
    return np.array([truth[i] for i in ids[union]]),np.array(masks)[:,union]


def payoff_table(t):
    # All balances are identical. Price each possible event once using the lending economics schedule.
    # Codes 0..T-1 mean default, T..2T-2 prepayment, 2T-1 maturity.
    lookups = []
    for code in range(2*t.months):
        m = code % t.months
        counts = np.zeros((t.months,5))
        counts[:m+1,0] = 1
        counts[:m,4] = 1
        counts[m,1 if code<t.months else 3 if m==t.months-1 else 2] = 1
        flows = lab.schedule(counts,t)
        lookups.append([lab.total(flows,"pv"),t.lgd*lab.total(flows,"default_exposure")])
    return np.array(lookups).T.copy()


def event_codes(u,h,prepay,term):
    # Inverse geometric CDF. Default precedes payment in a same-month tie.
    with np.errstate(divide="ignore",invalid="ignore"):
        wait = -np.log1p(-np.minimum(u,1-1e-15)) / -np.log1p(-h)
    wait = np.where(h==0,term,wait)
    month = np.minimum(wait,term).astype(np.int32)+1
    return np.where(month<=prepay,month-1,term+prepay-1)


def simulate(pd,masks,scenario,n,seed):
    t = scenario.terms
    stressed = pd*scenario.odds/(1-pd+pd*scenario.odds)
    h,smm = lab.hazards(stressed,t.cpr)
    lookup = payoff_table(t)
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    paths = np.empty((n,2,2))
    for start in range(0,n,128):
        chunk = slice(start,min(n,start+128))
        shape = (len(z[chunk]),len(pd))
        latent = math.sqrt(scenario.rho)*z[chunk,None]+math.sqrt(1-scenario.rho)*rng.normal(size=shape)
        prepay = np.minimum(rng.geometric(smm,size=shape),t.months) if smm else np.full(shape,t.months)
        codes = event_codes(ndtr(latent),h,prepay,t.months)
        for k,values in enumerate(lookup):
            amounts = values[codes]
            for j,mask in enumerate(masks):
                paths[chunk,j,k] = amounts[:,mask].sum(axis=1)
    # Independent analytical mean check. Correlation should change dispersion, not the mean.
    expected = []
    for mask in masks:
        rows = lab.schedule(lab.survival(stressed[mask],t),t)
        expected.append([lab.total(rows,"pv"),t.lgd*lab.total(rows,"default_exposure")])
    se = paths.std(axis=0,ddof=1)/math.sqrt(n)
    if np.any(abs(paths.mean(axis=0)-expected)>6*se+1e-6):
        raise ValueError("Path means inconsistent with analytical cash flows")
    return paths,np.array(expected)


def tail(loss):
    # Require multiples of 100 paths so the worst 1% contains an integer number.
    ordered = np.sort(loss)
    k = len(loss)//100
    return ordered[-k-1],ordered[-k:].mean()


def metrics(paths,expected,count):
    npv,loss = paths.T
    var,es = tail(loss)
    downside,shortfall = tail(-npv)
    return dict(loans=count,analytic_npv=expected[0],mean_npv=npv.mean(),npv_se=npv.std(ddof=1)/math.sqrt(len(npv)),
                negative_npv=(npv<0).mean(),npv_p01=-downside,worst_1pct_npv=-shortfall,
                worst_npv_per_loan=-shortfall/count,analytic_el=expected[1],mean_credit_loss=loss.mean(),
                loss_sd=loss.std(ddof=1),loss_var99=var,loss_es99=es,es_per_loan=es/count,
                var_minus_el=var-loss.mean())


def paired(paths,seed):
    a,b = paths[:,:,0].T
    delta = b-a
    # Resample entire worlds, preserving shared borrowers and shocks across policies.
    rng = np.random.default_rng(seed+1)
    diffs = []
    k = len(a)//100
    for _ in range(500):
        idx = rng.integers(len(a),size=len(a))
        diffs.append(np.partition(b[idx],k-1)[:k].mean()-np.partition(a[idx],k-1)[:k].mean())
    lo,hi = np.quantile(diffs,[.025,.975])
    return dict(mean_delta=delta.mean(),delta_se=delta.std(ddof=1)/math.sqrt(len(delta)),
                boosting_better=(delta>0).mean(),delta_worst_npv=tail(-a)[1]-tail(-b)[1],
                tail_delta_low=lo,tail_delta_high=hi,worst_paired_delta=-tail(-delta)[1])


def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(n,seed):
    if n<1000 or n%100:
        raise ValueError("Use a multiple of 100, at least 1,000 paths")
    OUT.mkdir(exist_ok=True)
    pd,masks = portfolios()
    summary,comparisons,worlds = [],[],{}
    for s in SCENARIOS:
        paths,expected = simulate(pd,masks,s,n,seed)
        worlds[s.name]=paths
        for j,name in enumerate(lab.MODELS):
            summary.append(dict(scenario=s.name,model=name,paths=n,seed=seed,rho=s.rho,odds=s.odds,
                                funding=s.terms.funding,lgd=s.terms.lgd,lag=s.terms.lag,
                                **metrics(paths[:,j],expected[j],int(masks[j].sum()))))
        comparisons.append(dict(scenario=s.name,**paired(paths,seed)))
        print(s.name,"completed",flush=True)
    save("risk.csv",summary)
    save("paired.csv",comparisons)
    with (OUT/"paths.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["scenario","world","card_npv","card_loss","boost_npv","boost_loss"])
        for name,paths in worlds.items():
            w.writerows((name,i,*row) for i,row in enumerate(paths.reshape(n,4)))
    render(summary,comparisons,worlds,n,seed)


def render(summary,comparisons,worlds,n,seed):
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    a,b,c,d = axes.flat
    colors = ["#245581","#d25f31"]
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    for j,model in enumerate(lab.MODELS):
        x = worlds["Base"][:,j,0]/1000
        a.hist(x,bins=80,density=True,histtype="step",linewidth=2,label=model,color=colors[j])
        k = n//20
        b.plot(np.arange(1,k+1)/n*100,np.sort(x)[:k],color=colors[j],label=model)
        ix = np.arange(len(worlds))+(j-.5)*.37
        c.bar(ix,[r["negative_npv"]*100 for r in summary[j::2]],.36,color=colors[j])
        d.bar(ix,[r["es_per_loan"] for r in summary[j::2]],.36,color=colors[j])
    a.axvline(0,color="grey",ls="--")
    a.legend(frameon=False)
    a.set(title="01   Base case · equity NPV",xlabel="NPV (€ thousands)",ylabel="Density")
    b.set(title="02   Worst 5% of base outcomes",xlabel="Percentile",ylabel="NPV (€ thousands)")
    c.set(title="03   Chance of negative NPV",ylabel="Probability (%)")
    d.set(title="04   Credit loss in the worst 1%",ylabel="Mean loss per €1,000 lent (€)")
    for ax in (c,d):
        ax.set_xticks(np.arange(len(worlds)),list(worlds),fontsize=9)
    fig.suptitle(f"Synthetic lifetime portfolio risk   /   {n:,} paired worlds per scenario",fontsize=16,weight="bold")
    fig.savefig(OUT/"risk.png",dpi=140)
    plt.close(fig)
    money = lambda x:f"{x:,.0f}"
    headline = table(["Scenario","Portfolio","Analytical NPV","Mean NPV","P(NPV < 0)","Worst 1% NPV","Worst NPV / loan"],
                     [[r["scenario"],r["model"],money(r["analytic_npv"]),money(r["mean_npv"]),f"{r['negative_npv']:.2%}",
                       money(r["worst_1pct_npv"]),f"{r['worst_npv_per_loan']:.2f}"] for r in summary])
    credit = table(["Scenario","Portfolio","Mean loss","Loss SD","99% VaR","99% ES","ES / loan"],
                   [[r["scenario"],r["model"],*[money(r[k]) for k in ("mean_credit_loss","loss_sd","loss_var99","loss_es99")],
                     f"{r['es_per_loan']:.2f}"] for r in summary])
    paired_table = table(["Scenario","Mean difference","P(boosting wins)","Tail mean difference","95% MC interval","Worst 1% of differences"],
                         [[r["scenario"],money(r["mean_delta"]),f"{r['boosting_better']:.2%}",money(r["delta_worst_npv"]),
                           f"{money(r['tail_delta_low'])} to {money(r['tail_delta_high'])}",money(r["worst_paired_delta"])]
                          for r in comparisons])
    assumptions = table(["Scenario","Latent correlation","12m odds multiplier","Funding","LGD","Recovery lag"],
                        [[s.name,f"{s.rho:.0%}",s.odds,f"{s.terms.funding:.0%}",f"{s.terms.lgd:.0%}",s.terms.lag] for s in SCENARIOS])
    report = f"""# Monte Carlo Portfolio Tail Risk

Synthetic experiment · {n:,} paired worlds per scenario · seed {seed} · euros. The scorecard approves {summary[0]['loans']:,} loans and boosting approves {summary[1]['loans']:,}. Each loan starts at €1,000.

![Risk comparison](risk.png)

## Equity value

{headline}

Worst 1% NPV averages the lowest {n//100:,} portfolio NPVs separately for each strategy. Higher is better. NPV includes discounted funding and recovery cash flows. A zero observed frequency means no occurrence in this run.

## Principal loss

{credit}

Credit loss equals outstanding principal at default times LGD, before discounting. SD is loss volatility. VaR is the empirical 99th percentile using the nearest rank. ES averages the largest {n//100:,} losses. Lower is better. Tail NPV and credit ES can select different worlds.

## Paired strategy comparison

{paired_table}

All differences are boosting minus scorecard. Tail mean difference compares each strategy's own worst 1%. The last column instead ranks the paired changes themselves. The paired bootstrap resamples whole worlds 500 times. Its interval estimates simulation noise in the tail mean difference only. It excludes uncertainty in the assumed economic model.

## Scenario design

{assumptions}

The approval masks are fixed before accessing the shared synthetic PDs. We multiply each loan's default odds by the scenario factor and calibrate a constant monthly hazard to the adjusted year-one PD including competing prepayments. Higher odds represent a hypothetical deterioration in borrower conditions. No unemployment relationship was estimated.

The default clock uses a Gaussian one-factor copula with one economy-wide shock and a separate borrower shock. Correlation is between latent drivers. Prepayment clocks are independent. Default precedes prepayment on ties. The same seed aligns shocks across scenarios. Both portfolios always share outcomes on overlapping loans.

Each exit month is valued from the lending economics schedule. Contract term 24 months, coupon 12%, CPR 10%, debt share 80%, equity hurdle 10%, upfront cost 1%, monthly servicing €0.50. Recovery delays are in months after default. The model checks mean NPV and loss against analytical expectations to within six Monte Carlo standard errors.

These are assumed stresses on synthetic borrowers, not fitted forecasts. Constant hazards beyond month 12, identical loan sizes, a single systemic factor and fixed within-scenario LGD simplify real tail behaviour. No live lending decisions are made.
"""
    (OUT/"Risk.md").write_text(report,encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths",type=int,default=30000)
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    run(args.paths,args.seed)
