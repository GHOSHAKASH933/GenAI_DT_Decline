"""
R6 on the real records: the doubly robust (DML) estimate of the insulin effect of
genai_dt.dr_baseline, on the training patients of each split used by the other real-data analyses.

Three window sets: all windows; windows with no meal recorded in the two hours before or after the
forecast start (correction doses only); and windows with a meal. The confounded raw association of
real_experiments.raw_association is reported alongside. There is no ground truth for the size of
the effect in real data; the expected sign is positive (insulin lowers glucose).

    python realdata/real_dr.py --seeds 8 --data ../GenAI_DT_Glucose/data
    python realdata/real_dr.py --cohort hupa --data ../GenAI_DT_Glucose/data --out results/hupa_dr.json
"""
from __future__ import annotations
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_experiments as R            # configures genai_dt.data for the 15-minute records
from genai_dt import dr_baseline as DR
import hupa

D = R.D


def pack_groups(recs, stride):
    xs, ys, gs = [], [], []
    for r in recs:
        x, y = R.windows(r, stride)
        if len(x):
            xs.append(x); ys.append(y); gs += [r["pid"] + r["dtype"]] * len(x)
    return np.concatenate(xs), np.concatenate(ys), np.asarray(gs)


def meal_mask(X):
    K, H, lo = D.CONTEXT, D.HORIZON, D.CONTEXT * 3
    return (X[:, 2 * K:3 * K].sum(1) > 0) | (X[:, lo + H:lo + 2 * H].sum(1) > 0)


def run_seed(recs, seed, cfg):
    t0 = time.time()
    sp = R.split(recs, seed)
    X, Y, G = pack_groups(sp["train"], cfg["stride"])
    meal = meal_mask(X)
    subsets = {"all": np.ones(len(X), bool), "no_meal": ~meal, "meal": meal}
    res = dict(seed=seed, n_patients=len(np.unique(G)), dml={}, raw={})
    for sname, m in subsets.items():
        res["raw"][sname] = R.raw_association(X[m], Y[m])
        for lname, make in DR.learners(seed).items():
            t = time.time()
            r = DR.dml(X[m], Y[m], G[m], make, folds=cfg["folds"])
            r["seconds"] = round(time.time() - t, 1)
            res["dml"][f"{sname}|{lname}"] = r
            print(f"  seed {seed} {sname:8s} {lname:9s} effect={r['effect']:6.2f} ({r['lo']:6.2f} to "
                  f"{r['hi']:6.2f}) resid={r['resid_share']:.3f} dosed={r['dosed']:.4f} n={r['n']} "
                  f"raw={res['raw'][sname]:6.2f} ({r['seconds']}s)", flush=True)
    res["seconds"] = round(time.time() - t0)
    return res


CFG = dict(stride=2, folds=5)
QUICK = dict(stride=6, folds=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "real_dr.json"))
    ap.add_argument("--cohort", choices=("shanghai", "hupa"), default="shanghai")
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    recs = R.load_all(a.data) if a.cohort == "shanghai" else hupa.load_all(a.data)
    print(f"R6 on {len(recs)} records; config {cfg}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(recs, s, cfg))
        with open(a.out, "w") as f:
            json.dump(dict(config=cfg, dataset="ShanghaiT1DM+ShanghaiT2DM" if a.cohort == "shanghai" else "HUPA-UCM", runs=runs), f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
