"""Monotone WoE credit scorecard and drift monitoring on synthetic loans."""
import csv
import json
import math
from pathlib import Path
import credit_lab as lab
from credit_lab import np, plt, expit, LogisticRegression

OUT = Path(__file__).with_name("scorecard_lab")
FACTOR = 20 / math.log(2)
OFFSET = 600 - FACTOR * math.log(20)
# Expected direction of default risk as each input increases, specified before fitting.
DIRECTION = [1, 1, 1, -1, 1, -1]


def load():
    with (lab.OUT/"loans.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    x = np.array([[float(r[k]) for k in lab.NAMES] for r in rows])
    y = np.array([int(r["default_12m"]) for r in rows])
    year = np.array([int(r["cohort"]) for r in rows])
    ids = np.array([int(r["id"]) for r in rows])
    if len(set(ids)) != 30000 or len(ids)!=30000 or not np.isin(y,[0,1]).all() or not np.isfinite(x).all():
        raise ValueError("Check baseline validation inputs")
    if any((year==t).sum()!=6000 for t in range(1,6)):
        raise ValueError("Unexpected cohort sizes")
    with (lab.OUT/"predictions.csv").open(encoding="utf-8-sig") as f:
        saved = {int(r["id"]):r for r in csv.DictReader(f)}
    test = year==5
    if set(saved)!=set(ids[test]) or any(int(saved[i]["default_12m"])!=v for i,v in zip(ids[test],y[test])):
        raise ValueError("Saved comparison does not match test IDs and outcomes")
    return ids,year,x,y,np.array([float(saved[i]["Boosting"]) for i in ids[test]])


def shares(counts):
    smoothed = np.asarray(counts,dtype=float)+.5
    return smoothed/smoothed.sum()


def evidence(good,bad):
    g,b = shares(good),shares(bad)
    w = np.log(g/b)
    return w,(g-b)*w


def cuts_for(x,y,direction):
    # Candidate cut points, followed by pooling adjacent sparse or reversed bins.
    cuts = np.unique(np.quantile(x,np.arange(1,10)/10))
    cuts = cuts[(cuts>x.min()) & (cuts<=x.max())]
    while len(cuts):
        idx = np.searchsorted(cuts,x,side="right")
        n = np.bincount(idx,minlength=len(cuts)+1)
        bad = np.bincount(idx,weights=y,minlength=len(n))
        small = np.flatnonzero((n<.05*len(x)) | (bad<10) | ((n-bad)<10))
        if len(small):
            i = small[0]
            merge = i-1 if i and (i==len(cuts) or n[i-1]<=n[i+1]) else i
        else:
            w,_ = evidence(n-bad,bad)
            wrong = np.flatnonzero((direction*np.diff(bad/n)<0) | (direction*np.diff(w)>0))
            if not len(wrong):
                break
            merge = wrong[0]
        cuts = np.delete(cuts,merge)
    return cuts


def design(x,bins):
    if not np.isfinite(x).all():
        raise ValueError("Missing or infinite inputs are unsupported")
    return np.column_stack([b["woe"][np.searchsorted(b["cuts"],col,side="right")]
                            for b,col in zip(bins,x.T,strict=True)])


def fit(x,y):
    bins = []
    for col,d in zip(x.T,DIRECTION,strict=True):
        cuts = cuts_for(col,y,d)
        idx = np.searchsorted(cuts,col,side="right")
        good,bad = [np.bincount(idx[y==v],minlength=len(cuts)+1) for v in (0,1)]
        w,iv = evidence(good,bad)
        bins.append(dict(cuts=cuts, good=good, bad=bad, woe=w, iv=iv))
    model = LogisticRegression(max_iter=1000,tol=1e-9).fit(design(x,bins),y)
    return bins,model


def stability(reference,current,cuts):
    def distribution(x):
        return shares(np.bincount(np.searchsorted(cuts,x,side="right"),minlength=len(cuts)+1))
    r,c = distribution(reference),distribution(current)
    return ((c-r)*np.log(c/r)).sum()


def write(name,headers,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def plot(iv,psi,yt,card,boost,scores):
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    a,b,c,d = axes.flat
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
    order = np.argsort(iv)
    a.barh(np.array(lab.NAMES)[order],np.array(iv)[order],color="#157f78")
    a.set(title="01   Training information value",xlabel="IV")
    for name,color in [("Scorecard","#157f78"),("Boosting","#d36a35")]:
        b.plot([3,4,5],psi[name],marker="o",label=name,color=color)
    b.set(title="02   Score distribution drift",ylabel="PSI vs years 1–2",xticks=[3,4,5],xlabel="Cohort")
    b.legend(frameon=False)
    c.hist([scores[yt==0],scores[yt==1]],stacked=True,bins=24,color=["#2a678b","#e77848"],label=["Performing","Default"])
    c.set(title="03   Test scores",xlabel="Points (higher is safer)",ylabel="Loans")
    c.legend(frameon=False)
    d.plot([0,1],[0,1],"--",color="grey")
    for name,p,color in [("Scorecard",card,"#157f78"),("Boosting",boost,"#d36a35")]:
        _,_,est,obs = zip(*lab.calibration(yt,p))
        d.plot(est,obs,"o-",label=name,color=color)
    d.set(title="04   Test calibration",xlabel="Mean predicted PD",ylabel="Observed default rate")
    d.legend(frameon=False)
    fig.suptitle("Credit scorecard   /   synthetic portfolio",fontsize=17,fontweight="bold")
    fig.savefig(OUT/"comparison.png",dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    ids,year,x,y,stored = load()
    train,test = year<=2,year==5
    bins,model = fit(x[train],y[train])
    coeff = model.coef_[0]
    base = OFFSET-FACTOR*model.intercept_[0]
    contributions = -FACTOR*design(x,bins)*coeff
    points = base+contributions.sum(axis=1)
    card = expit((OFFSET-points)/FACTOR)
    np.testing.assert_allclose(card,model.predict_proba(design(x,bins))[:,1],atol=1e-12,rtol=0)
    # Refit the unchanged boosting baseline to obtain training and monitoring scores.
    boost = lab.fit_models(year-1,x,y)["Boosting"](x)
    np.testing.assert_allclose(boost[test],stored,rtol=0,atol=1e-10)
    detail,iv = [],[]
    for name,b,beta in zip(lab.NAMES,bins,coeff):
        edges = [-np.inf,*b["cuts"],np.inf]
        iv.append(b["iv"].sum())
        for j,(g,bad,w,v) in enumerate(zip(b["good"],b["bad"],b["woe"],b["iv"])):
            detail.append([name,edges[j],edges[j+1],g,bad,bad/(g+bad),w,v,beta,-FACTOR*beta*w])
    write("bins.csv",["Feature","From inclusive","To exclusive","Performing","Defaults","Default rate","WoE","IV part","Coefficient","Points"],detail)
    write("points.csv",["ID","Cohort","Base",*lab.NAMES,"Total","Card PD","Boost PD","Default"],
          ([i,t,base,*parts,s,p,q,v] for i,t,parts,s,p,q,v in zip(ids,year,contributions,points,card,boost,y)))
    spec = dict(base=base,offset=OFFSET,factor=FACTOR,intervals="[lower, upper)",features={
        name:dict(cuts=b["cuts"].tolist(),points=(-FACTOR*beta*b["woe"]).tolist())
        for name,b,beta in zip(lab.NAMES,bins,coeff)})
    (OUT/"scorecard.json").write_text(json.dumps(spec,indent=2),encoding="utf8")
    psi = {}
    for name,values,b in zip(lab.NAMES,x.T,bins):
        psi[name] = [stability(values[train],values[year==t],b["cuts"]) for t in (3,4,5)]
    for name,values in [("Scorecard",points),("Boosting",boost)]:
        cuts = np.unique(np.quantile(values[train],np.arange(1,10)/10))
        psi[name] = [stability(values[train],values[year==t],cuts) for t in (3,4,5)]
    ph = ["Variable","Train IV","PSI Y3","PSI Y4","PSI Y5"]
    drift = [[name,iv[i] if i<len(iv) else None,*vals] for i,(name,vals) in enumerate(psi.items())]
    write("stability.csv",ph,drift)
    yt = y[test]
    mh = ["Model","AUC","Gini","KS","Brier","Log loss","Mean PD","Observed"]
    metrics = [[name,*lab.evaluate(yt,p[test])] for name,p in [("Scorecard",card),("Boosting",boost)]]
    write("metrics.csv",mh,metrics)
    write("policy.csv",["Model","PD ceiling","Approved","Approval rate","Default rate","Defaults","Net per applicant"],
          ([name,*r] for name,p in [("Scorecard",card),("Boosting",boost)] for r in lab.policy(yt,p[test])))
    delta,lo,hi = lab.paired_interval(yt,card[test],boost[test])
    cutoff = .06/.51
    accept_card,accept_boost = card<=cutoff,boost<=cutoff
    different = test & (accept_card!=accept_boost)
    write("disagreements.csv",["ID","Card PD","Boost PD","Approved by","Default"],
          ([ids[j],card[j],boost[j],"Scorecard" if accept_card[j] else "Boosting",y[j]]
           for j in np.flatnonzero(different)))
    plot(iv,psi,yt,card[test],boost[test],points[test])
    i = np.flatnonzero(ids==28319)[0]
    def fmt(rows):
        return [[r[0],*["—" if v is None else f"{v:.5f}" for v in r[1:]]] for r in rows]
    example = [[name,x[i,j],design(x[i:i+1],bins)[0,j],contributions[i,j]] for j,name in enumerate(lab.NAMES)]
    report = f"""# Credit scorecard validation

Synthetic consumer loans only. Years 1–2 supplied 12,000 training rows. Years 3–5 monitor drift. Year 5 is the same 6,000-loan comparison sample used in the baseline validation module. The boosting predictions match the saved values by loan ID. Year 5 results have been seen before, so this is a retrospective comparison.

![Model comparison](comparison.png)

## Year 5 performance

{lab.table(mh,fmt(metrics))}

Higher AUC, Gini and KS indicate better ranking. Lower Brier and log loss indicate better probability estimates. Scorecard minus boosting log loss is {delta:.6f}. The paired 95% bootstrap interval is [{lo:.6f}, {hi:.6f}] using 2,000 test resamples with fixed models. Positive values favour boosting.

## Information and stability

{lab.table(ph,fmt(drift))}

Training deciles are merged for sparse bins and reversals of the prespecified risk direction. Each final bin needs 5% of training loans and at least ten outcomes of each class unless only one bin remains. WoE is log of performing share divided by default share. IV sums share differences times WoE. All six variables remain in the model. IV measures univariate separation and can double-count correlated signals.

PSI compares each later cohort with training using frozen feature bins or model-specific training deciles. Each distribution uses a half-count per bin. A higher PSI indicates more movement. PSI alone cannot establish deteriorating model performance.

## Loan 28319

{lab.table(["Input","Value","WoE","Points"],fmt(example))}

Base {base:.4f} plus feature points gives {points[i]:.4f} points. Scorecard PD {card[i]:.3%}. Boosting PD {boost[i]:.3%}. Higher scores mean lower risk. At 600 points the performing-to-default odds are 20 to 1. Each 20 extra points doubles those odds. Display values are rounded after calculation.

## Decision comparison

At the baseline illustrative cut-off of {cutoff:.4%}, the scorecard approves {accept_card[test].sum()} loans and boosting approves {accept_boost[test].sum()}. Of {different.sum()} disagreements, {(different & accept_card).sum()} are approved only by the scorecard and {(different & accept_boost).sum()} only by boosting. See disagreements.csv for the individual cases. The cut-off assumes 6% net gain on performing loans and 45% loss on defaults, with equal balances.

## Limitations

This exercise assumes fully observed outcomes and finite inputs. The scorecard is additive and cannot directly represent the utilisation and buffer interaction. Cut points and WoE use training outcomes, so training performance would be optimistic. No causal, fairness or production suitability conclusions follow from these synthetic data.
"""
    (OUT/"Validation.md").write_text(report,encoding="utf8")
    print(report)


if __name__=="__main__":
    main()
