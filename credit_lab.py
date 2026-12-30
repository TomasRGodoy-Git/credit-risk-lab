"""Synthetic credit risk validation lab. No customer data or live decisions."""
import csv
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = BASE / "credit_lab"
SEED = 1401
NAMES = ["Debt service ratio", "Utilisation", "Prior arrears", "History (years)",
         "Recent enquiries", "Liquid buffer (months)"]
SPLITS = ["Train", "Train", "Calibrate", "Select", "Test"]


def true_pd(x):
    """Known data-generating equation. The models never receive this column."""
    debt, use, late, years, searches, buffer = x.T
    z = (-3.15 + 3.2*(debt-.3) + 1.8*(use-.4) + .75*late
         - .065*(years-7) + .15*searches - .18*buffer
         + 1.15*((use>.75) & (buffer<1)) + .85*(debt>.52))
    return expit(z)


def simulate(n=6000, seed=SEED):
    """Five independent annual snapshots, each with a complete 12-month outcome."""
    rng = np.random.default_rng(seed)
    year = np.repeat(np.arange(5), n)
    size = len(year)
    stress = rng.normal(0, 1, size) + year*.09
    debt = expit(-1 + .55*stress + rng.normal(0,.68,size))
    use = expit(-.55 + .85*stress + rng.normal(0,1,size))
    late = rng.poisson(.22*np.exp(.55*stress)).clip(0,5)
    years = rng.gamma(2.2,3.6,size).clip(.5,30)
    searches = rng.poisson(1.3*np.exp(.35*stress)).clip(0,12)
    buffer = rng.lognormal(.65-.6*stress,.85,size).clip(.05,18)
    x = np.column_stack([debt,use,late,years,searches,buffer])
    pd = true_pd(x)
    return year, x, rng.binomial(1,pd), pd


def fit_models(year,x,y):
    train, cal = year < 2, year == 2
    models = {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Decision tree": DecisionTreeClassifier(max_depth=5,min_samples_leaf=150,random_state=SEED),
        "Boosting": GradientBoostingClassifier(n_estimators=100,learning_rate=.06,
                      max_depth=3,min_samples_leaf=60,random_state=SEED)}
    rates = {"Constant":lambda a: np.full(len(a),y[train].mean())}
    for name,model in models.items():
        model.fit(x[train],y[train])
        rates[name] = lambda a,m=model: m.predict_proba(a)[:,1]
    # Platt scaling learns an intercept and slope on a separate cohort.
    boost = models["Boosting"]
    def margin(a):
        return boost.decision_function(a).reshape(-1,1)
    scale = LogisticRegression(C=1e5).fit(margin(x[cal]),y[cal])
    rates["Scaled boosting"] = lambda a: scale.predict_proba(margin(a))[:,1]
    return rates


def evaluate(y,p):
    fpr,tpr,_ = roc_curve(y,p)
    auc = roc_auc_score(y,p)
    return [auc,2*auc-1,max(tpr-fpr),brier_score_loss(y,p),log_loss(y,p),p.mean(),y.mean()]


def paired_interval(y, first, second):
    """Resample the same loans for both fitted models."""
    def losses(p):
        return -np.log(np.clip(np.where(y,p,1-p),1e-15,1))
    diff = losses(first)-losses(second)
    rng = np.random.default_rng(SEED)
    means = [rng.choice(diff,len(diff)).mean() for _ in range(2000)]
    return diff.mean(), *np.quantile(means,[.025,.975])


def calibration(y,p):
    groups = np.minimum((p*10).astype(int),9)
    return [(g/10,int(sum(groups==g)),p[groups==g].mean(),y[groups==g].mean())
            for g in np.unique(groups)]


def shapley(predict, row, background):
    """Exact coalition enumeration for a finite empirical reference set."""
    d = len(row)
    masks = (np.arange(2**d)[:,None] & (1 << np.arange(d))) != 0
    hybrids = np.where(masks[:,None,:],row,background)
    values = predict(hybrids.reshape(-1,d)).reshape(len(masks),-1).mean(axis=1)
    phi = np.zeros(d)
    for i in range(d):
        for s in np.flatnonzero(~masks[:,i]):
            k = int(masks[s].sum())
            phi[i] += (values[s | (1 << i)]-values[s]) / (d*math.comb(d-1,k))
    np.testing.assert_allclose(values[0]+phi.sum(),values[-1],atol=1e-10)
    return values[0],phi


def policy(y,p):
    # Equal principal, net gain of 6% if performing and 45% loss if defaulted.
    for cutoff in (.05,.10,.06/(.06+.45),.15,.20,1.0):
        accept = p <= cutoff
        value = np.where(y,-.45,.06)*accept
        yield [cutoff,int(accept.sum()),accept.mean(),y[accept].mean() if accept.any() else None,
               int(y[accept].sum()),value.mean()]


def save(name,headers,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def table(headers,rows):
    def line(r):
        return "| "+" | ".join(map(str,r))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*map(line,rows)])


def plot(y,preds,winner,phi,truth):
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    roc,cal,dist,why = axes.flat
    for ax in axes.flat:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    for name,p in preds.items():
        if name == "Constant":
            continue
        fpr,tpr,_ = roc_curve(y,p)
        roc.plot(fpr,tpr,label=f"{name}  {roc_auc_score(y,p):.3f}",lw=2 if name==winner else 1)
    roc.plot([0,1],[0,1],"--",color="grey")
    roc.set(title="01   Ranking on the final cohort",xlabel="False positive rate",ylabel="True positive rate")
    roc.legend(fontsize=8,frameon=False)
    p = preds[winner]
    _,counts,est,obs = zip(*calibration(y,p))
    cal.plot([0,1],[0,1],"--",color="grey")
    cal.scatter(est,obs,s=25+np.sqrt(counts)*3,color="#007e80")
    cal.set(title="02   Calibration  /  larger dots mean more loans",xlabel="Mean predicted PD",ylabel="Observed default rate")
    dist.hist([p[y==0],p[y==1]],bins=np.linspace(0,1,21),stacked=True,
              color=["#2a678b","#e77848"],label=["Performing","Default"])
    dist.set(title="03   Predicted risk distribution",xlabel="12-month PD",ylabel="Loans")
    dist.legend(frameon=False)
    pos = np.arange(len(phi))
    why.barh(pos+.18,phi*100,.35,label="Selected model",color="#007e80")
    why.barh(pos-.18,truth*100,.35,label="Simulator",color="#e77848")
    why.set_yticks(pos,NAMES)
    why.axvline(0,color="black",lw=.8)
    why.set(title="04   One loan explained",xlabel="Contribution in percentage points")
    why.legend(fontsize=8,frameon=False)
    fig.suptitle("Synthetic credit lab   /   "+winner,fontsize=17,fontweight="bold")
    fig.savefig(OUT/"validation.png",dpi=145)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    year,x,y,pd = simulate()
    save("loans.csv",["id","cohort","split",*NAMES,"default_12m","simulator_pd_audit_only"],
         ([i,int(t)+1,SPLITS[t],*x[i],y[i],pd[i]] for i,t in enumerate(year)))
    rates = fit_models(year,x,y)
    val,test = year==3,year==4
    losses = {name:log_loss(y[val],fn(x[val])) for name,fn in rates.items()}
    winner = min(losses,key=losses.get)
    preds = {name:fn(x[test]) for name,fn in rates.items()}
    yt = y[test]
    p = preds[winner]
    headers = ["Model","Selection log loss","AUC","Gini","KS","Brier","Test log loss","Mean PD","Default rate"]
    results = [[k,losses[k],*evaluate(yt,v)] for k,v in preds.items()]
    delta,lo,hi = paired_interval(yt,preds["Boosting"],preds["Logistic"])
    save("metrics.csv",headers,results)
    save("predictions.csv",["id","default_12m","simulator_pd",*preds],zip(np.flatnonzero(test),yt,pd[test],*preds.values()))
    save("calibration.csv",["lower_PD","loans","mean_PD","default_rate"],calibration(yt,p))
    policies = list(policy(yt,p))
    ph = ["PD ceiling","Approved","Approval rate","Default rate","Defaults","Net per applicant"]
    save("policy.csv",ph,policies)

    # Choose the loan closest to the illustrative break-even PD without using its outcome.
    i = np.flatnonzero(test)[np.argmin(abs(p-.06/.51))]
    ref = x[np.random.default_rng(SEED).choice(np.flatnonzero(year<2),128,replace=False)]
    base,phi = shapley(rates[winner],x[i],ref)
    actual,truth = shapley(true_pd,x[i],ref)
    eh = ["Feature","Value","Model change (pp)","Simulator change (pp)"]
    explanation = list(zip(NAMES,x[i],phi*100,truth*100))
    save("explanation.csv",eh,explanation)
    plot(yt,preds,winner,phi,truth)
    formatted = lambda rows: [[r[0],*[f"{v:.4f}" for v in r[1:]]] for r in rows]
    scenario = [[f"{c:.2%}",n,f"{a:.2%}",f"{d:.2%}" if d is not None else "—",k,f"{g:.2%}"]
                for c,n,a,d,k,g in policies]
    cohorts = [[t+1,SPLITS[t],int(sum(year==t)),f"{y[year==t].mean():.2%}"] for t in range(5)]
    report = f"""# Credit risk validation lab

**{winner}** had the lowest log loss on cohort 4. Cohort 5 was reserved for final evaluation.
All 30,000 loans and outcomes are synthetic. Seed {SEED}. Portfolio demonstration only.

![Validation charts](validation.png)

## Population and timing

{table(["Year","Purpose","Loans","Default rate"],cohorts)}

Each year represents a separate set of applicants followed for 12 months. A latent stress factor shifts upward each year and affects several inputs. The underlying risk equation stays fixed. Higher debt service, arrears and utilisation raise risk. A small cash buffer combined with high utilisation adds a penalty. Outcomes are random draws from the true PD. The model sees only the six application features.

## Model comparison

{table(headers,formatted(results))}

AUC measures how often a default receives a higher predicted risk than a performing loan, with half credit for ties. Gini equals twice AUC minus one. KS is the maximum separation between cumulative score distributions. Higher is better for these three metrics. Lower Brier and log loss indicate better probability predictions. Log loss penalises confidently wrong predictions heavily.

The constant benchmark assigns the training default rate to everyone. Scaled boosting fits a logistic calibration model on year 3. Inspect calibration.csv for counts before interpreting extreme bands. Small differences in a single run may be sampling noise.

Boosting minus logistic test log loss was {delta:.5f}. The paired 95% bootstrap interval was [{lo:.5f}, {hi:.5f}] using 2,000 resamples of the same test loans. Negative values favour boosting. This interval covers test sampling uncertainty only, with the trained models fixed.

## Local explanation · loan {i}

Model reference {base:.2%} → predicted PD {base+phi.sum():.2%}. Simulator reference {actual:.2%} → true PD {pd[i]:.2%}.

{table(eh,formatted(explanation))}

This example is closest to the illustrative break-even PD. Each row gives the average marginal contribution over all feature orderings. We enumerate all 64 feature subsets using the same 128 training loans as background. The contributions sum to the change from each reference. These are interventional Shapley values on the probability scale. Correlated inputs can produce unusual combinations when mixed. The contributions do not establish causal effects.

## Illustrative policy

{table(ph,scenario)}

Each loan has one unit of principal. A performing loan earns 0.06, a default loses 0.45 and a declined loan earns zero. Expected net equals 0.06 minus 0.51 times PD. The implied break-even PD is {0.06/.51:.2%}. Net per applicant includes declines in the denominator. This table describes outcomes under predefined cut-offs. Do not select a production threshold from the test set.

## Limitations

Every simulated outcome is observable, including declined applications. Real lending data can have missing outcomes for declines, changing policy, funding costs and selection bias. The lab does not establish fairness, legal compliance or real-world performance. Repeat with different seeds and stronger drift before drawing general conclusions.
"""
    (OUT/"Validation.md").write_text(report,encoding="utf8")
    print(winner, i, base, base+phi.sum(),pd[i])
    print(table(headers,formatted(results)))
    print(table(ph,scenario))
    print(table(eh,formatted(explanation)))


if __name__ == "__main__":
    main()
