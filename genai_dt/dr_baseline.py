"""
R6  A doubly robust baseline: double machine learning (DML) for the insulin effect.

The twins in this study learn the effect of a dose as a by-product of forecasting. A causal
estimator targets it directly. We use the partially linear model of Robinson / Chernozhukov et al.:

    y = theta * a + g(w) + e,        a = m(w) + v,

where a is the queried dose (insulin at the first forecast step, in units), y is glucose at the
end of the two-hour horizon (mg/dL), and w is everything else the twins see: the glucose, insulin
and carbohydrate history and the rest of the planned insulin and meals. The nuisance functions
g and m are fitted with cross-fitting over patients (GroupKFold), and theta is the
residual-on-residual slope, which is Neyman-orthogonal and therefore robust to first-order errors
in either nuisance. Standard errors are cluster-robust by patient. The effect reported is -theta,
so positive values mean that insulin lowers glucose, as in the rest of the paper.

It returns the variance-weighted average effect over the training windows. It cannot give the
effect of a dose in a particular context, which is what a controller asks the twin for, so it is a
check on what the data identify, not a replacement for the twin.

Two nuisance learners are used: ridge regression and gradient-boosted trees.

    python -m genai_dt.dr_baseline --sim main --start 0 --seeds 8 --out results/dr_main.json
    python -m genai_dt.dr_baseline --sim uva  --start 0 --seeds 8 --out results/dr_uva.json
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from . import data as D

ROOT = Path(__file__).resolve().parents[1]


def learners(seed):
    return {"ridge": lambda: Ridge(alpha=1.0),
            "boosting": lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                                              random_state=seed)}


def dose_and_outcome(X, Y):
    """Queried dose (U), the other inputs, and glucose at the end of the horizon (mg/dL)."""
    lo = D.CONTEXT * 3
    a = X[:, lo].astype(np.float64) * D.I_SCALE
    w = np.delete(X, lo, axis=1).astype(np.float64)
    y = D.denorm(Y)[:, -1].astype(np.float64)
    return a, w, y


def dml(X, Y, groups, make, folds=5, dose_threshold=0.0):
    """Cross-fitted partially linear DML. Returns a dict with the effect (mg/dL per U, positive =
    glucose falls), its cluster-robust standard error and 95% interval, and overlap diagnostics."""
    a, w, y = dose_and_outcome(X, Y)
    groups = np.asarray(groups).astype(str)
    k = min(folds, len(np.unique(groups)))
    ra, ry = np.zeros_like(a), np.zeros_like(y)
    for tr, te in GroupKFold(k).split(w, y, groups):
        ra[te] = a[te] - make().fit(w[tr], a[tr]).predict(w[te])
        ry[te] = y[te] - make().fit(w[tr], y[tr]).predict(w[te])
    J = float((ra ** 2).mean())
    if J <= 0 or not np.isfinite(J):
        return dict(effect=float("nan"), se=float("nan"), lo=float("nan"), hi=float("nan"),
                    resid_share=0.0, dosed=float((a > dose_threshold).mean()), n=int(len(a)))
    theta = float((ra * ry).sum() / (ra ** 2).sum())
    psi = (ry - theta * ra) * ra
    cl = np.array([psi[groups == g].sum() for g in np.unique(groups)])
    se = float(np.sqrt((cl ** 2).sum()) / len(a) / J)
    eff = -theta
    return dict(effect=eff, se=se, lo=eff - 1.96 * se, hi=eff + 1.96 * se,
                resid_share=float(J / max(a.var(), 1e-12)),        # share of dose variance not explained by w
                dosed=float((a > dose_threshold).mean()), n=int(len(a)))


def run_seed(seed, cfg, sim="main"):
    if sim == "uva":
        from . import uva, intervention as I
        build_cohort = uva.build_cohort
        I.simulate_closed_loop = uva.simulate_closed_loop
    else:
        from .simulator import build_cohort
    from .intervention import build_interventional_cohort
    t0 = time.time()
    # identical cohort, split and training sets to genai_dt.generality.run_seed
    cohort = build_cohort(seed, patients_per_site=cfg["patients_per_site"], n_days=cfg["n_days"])
    train, calib, test = D.split_by_patient(cohort, seed)
    true_s = float(np.mean([r["params"].true_s_ins for r in test]))
    true_s_train = float(np.mean([r["params"].true_s_ins for r in train]))
    sets = {"observational": D.pack(train),
            "interventional_randomised": D.pack(build_interventional_cohort(train, cfg["n_days"], seed,
                                                                             state_independent=True)),
            "interventional_titrated": D.pack(build_interventional_cohort(train, cfg["n_days"], seed,
                                                                           state_independent=False))}
    res = {}
    for dname, (X, Y, P) in sets.items():
        for lname, make in learners(seed).items():
            t = time.time()
            r = dml(X, Y, P, make, folds=cfg["folds"])
            r.update(ratio=r["effect"] / true_s, ratio_lo=r["lo"] / true_s, ratio_hi=r["hi"] / true_s,
                     seconds=round(time.time() - t, 1))
            res[f"{dname}|{lname}"] = r
            print(f"  seed {seed} {dname:26s} {lname:9s} effect={r['effect']:6.2f} ({r['lo']:6.2f} to "
                  f"{r['hi']:6.2f}) ratio={r['ratio']:5.2f} resid={r['resid_share']:.3f} "
                  f"dosed={r['dosed']:.3f} ({r['seconds']}s)", flush=True)
    print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return dict(seed=seed, true_sensitivity=true_s, true_sensitivity_train=true_s_train, dml=res)


CFG = dict(patients_per_site=12, n_days=10, folds=5)
CFG_UVA = dict(CFG, patients_per_site=10)
QUICK = dict(patients_per_site=3, n_days=2, folds=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", choices=("main", "uva"), default="main")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = QUICK if a.quick else (CFG_UVA if a.sim == "uva" else CFG)
    out = a.out or str(ROOT / "results" / f"dr_{a.sim}.json")
    print(f"R6 DML on the {a.sim} simulator; config {cfg}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(s, cfg, a.sim))
        with open(out, "w") as f:
            json.dump(dict(config=cfg, simulator=a.sim, runs=runs), f, indent=1)
    print(f"wrote {out} ({len(runs)} seeds)")


if __name__ == "__main__":
    main()
