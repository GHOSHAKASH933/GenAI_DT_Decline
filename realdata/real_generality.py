"""
R5  The model-family comparison (E6) on the real ShanghaiT1DM/T2DM records.

The six model families of genai_dt.generality are trained on the routine-care
records with the patient splits, probe windows and measurements of
real_experiments.py (R1, R2, R4). Real records have no ground-truth insulin
effect, so for each model we report the learned two-hour glucose fall per IU
(sign and size), the share of probe windows with the wrong sign, the forecast
RMSE and the split-conformal coverage of the two-hour glucose minimum.

The CVAE, AR-Twin and deterministic MLP are retrained with the R1-R4 recipe
(25 epochs, same seeds), so their effects can be checked against
results/real_results.json. The Gaussian MLP, Transformer and diffusion twin use
the untuned E6 recipes (diffusion: 40 epochs). Sampled models are probed with
common random numbers, as in E6.

    python realdata/real_generality.py --start 0 --seeds 8 --out results/real_generality.json
    python realdata/real_generality.py --cohort hupa --out results/hupa_generality.json   # second cohort
"""
from __future__ import annotations
import argparse, json, time
import numpy as np

import real_experiments as R            # configures genai_dt.data for 15-minute records on import
from real_experiments import D, torch, split, pack, raw_association, DOSES, ROOT
from shanghai import load_all
import hupa
from genai_dt import generality as G
from genai_dt.conformal import ConformalGate, twin_quantiles

assert G.H == D.HORIZON and G.K == D.CONTEXT, "generality must be imported after the 15-minute configuration"


def slope_crn(model, X, n_samples=32, crn_seed=1234):
    """real_experiments.slope (meal channel cleared, doses 0-10 IU, 2-h glucose fall per IU),
    with every dose sampled from the same random numbers."""
    lo = D.CONTEXT * 3
    Xp = X.copy()
    Xp[:, lo + D.HORIZON:lo + 2 * D.HORIZON] = 0.0
    ends = []
    for d in DOSES:
        Xd = Xp.copy(); Xd[:, lo] = d / D.I_SCALE
        torch.manual_seed(crn_seed)
        with torch.no_grad():
            s = model.sample(torch.as_tensor(Xd), n_samples=n_samples, include_obs_noise=False)
        ends.append(D.denorm(s.mean(0).numpy())[:, -1])
    E = np.stack(ends); dv = np.asarray(DOSES); dc = dv - dv.mean()
    return -(dc[:, None] * (E - E.mean(0))).sum(0) / (dc ** 2).sum()


def coverage(model, Xca, Yca, Xte, Yte, Tte, alpha):
    """R2: split-conformal coverage of the 2-h minimum, overall and by diabetes type."""
    gate = ConformalGate(alpha=alpha).fit(model, Xca, Yca, match_action_support=False)
    ql, _, qh = twin_quantiles(model, Xte, alpha=alpha)
    y = D.denorm(Yte).min(1)
    ok = (y >= ql - gate.Q) & (y <= qh + gate.Q)
    out = dict(raw_cov=float(((y >= ql) & (y <= qh)).mean()), conf_cov=float(ok.mean()),
               conf_width=float(np.mean(qh - ql + 2 * gate.Q)))
    for grp in ("T1DM", "T2DM"):
        out[f"conf_cov_{grp}"] = float(ok[Tte == grp].mean()) if (Tte == grp).any() else float("nan")
    return out


def run_seed(recs, seed, cfg, models=G.MODELS):
    t0 = time.time()
    sp = split(recs, seed)
    Xtr, Ytr, _ = pack(sp["train"], cfg["stride"])
    Xca, Yca, _ = pack(sp["calib"], cfg["stride"])
    Xte, Yte, Tte = pack(sp["test"], cfg["stride"])
    rng = np.random.default_rng(seed)                               # the R3/R4 probe windows
    idx = rng.choice(len(Xte), size=min(cfg["probe_n"], len(Xte)), replace=False)
    probe, ptype = Xte[idx], Tte[idx]
    res = {}
    for name in models:
        t = time.time()
        m = G.train_model(name, Xtr, Ytr, seed, cfg)
        sl = slope_crn(m, probe, cfg["slope_samples"])
        row = dict(effect=float(sl.mean()), share_wrong_sign=float((sl < 0).mean()),
                   effect_T1DM=float(sl[ptype == "T1DM"].mean()) if (ptype == "T1DM").any() else float("nan"),
                   effect_T2DM=float(sl[ptype == "T2DM"].mean()),
                   rmse=G.mean_forecast_rmse(m, Xte, Yte))
        if name != "point_mlp":
            row.update(coverage(m, Xca, Yca, Xte, Yte, Tte, cfg["alpha"]))
        row["seconds"] = round(time.time() - t, 1)
        res[name] = row
        print(f"  seed {seed} {name:12s} effect={row['effect']:6.2f} wrong={row['share_wrong_sign']:.2f} "
              f"rmse={row['rmse']:5.1f} cov={row.get('conf_cov', float('nan')):.3f} ({row['seconds']}s)", flush=True)
    print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return dict(seed=seed, raw_association=raw_association(Xtr, Ytr), models=res,
                n_windows=dict(train=len(Xtr), calib=len(Xca), test=len(Xte), probe=len(probe)))


CFG = dict(R.CFG, epochs=25, diff_epochs=40, slope_samples=32)
QUICK = dict(R.QUICK, epochs=2, diff_epochs=2, slope_samples=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "real_generality.json"))
    ap.add_argument("--cohort", choices=("shanghai", "hupa"), default="shanghai",
                    help="hupa: the HUPA-UCM type 1 cohort (realdata/hupa.py), data in <data>/HUPA_UCM")
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 2)))
    recs = load_all(a.data) if a.cohort == "shanghai" else hupa.load_all(a.data)
    print(f"R5 on {len(recs)} records; config {cfg}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(recs, s, cfg))
        with open(a.out, "w") as f:
            json.dump(dict(config=cfg, dataset="ShanghaiT1DM+ShanghaiT2DM" if a.cohort == "shanghai" else "HUPA-UCM", models=list(G.MODELS), runs=runs), f, indent=1)
    print(f"wrote {a.out} ({len(runs)} seeds)")


if __name__ == "__main__":
    main()
