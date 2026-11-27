"""
Paper 2, second round of experiments. Runs on either simulator (--sim main | uva).

X1  How much randomised data does a twin need?
    A fraction f of the observational training windows is replaced by windows from
    the same training patients recorded under the randomised-dose exploration
    policy (total number of windows unchanged). For each f we train the CVAE twin,
    the action-residual twin and the Gaussian MLP (no latent) and report the share
    of the true insulin effect each recovers.

X2  Decision quality against true counterfactuals.
    For held-out patients we pick correction-relevant decision points and re-run
    the simulator once per candidate dose, so the true two-hour trajectory under
    every dose is known. Each model ranks the doses by predicted glycaemic risk
    (Kovatchev blood-glucose risk index, averaged over the horizon). We report the
    Spearman correlation between predicted and true risk across doses, the regret
    of the chosen dose and how often the chosen dose truly leads below 70 mg/dL.

X3  Alternative support gates.
    The k-NN action-support gate is compared with three other ways of deciding
    that a (state, dose) query is outside what the twin knows: Mahalanobis
    distance, distance to the k-th nearest training neighbour, and disagreement
    in a five-member deep ensemble of CVAE twins (epistemic uncertainty), plus the
    width of the conformal interval. Each gate's threshold is set on calibration
    patients so that it admits the same share of queries as the k-NN gate. We
    report how well each score flags large counterfactual errors (AUROC), the
    decision quality of the gated twin, and closed-loop outcomes.

X4  Does the latent absorb the dose?
    For CVAE twins trained on observational and on randomised data: number of
    active latent units and how well the posterior latent mean predicts the
    dose in the window (R^2), i.e. whether dose information is routed through z.
"""
from __future__ import annotations
import argparse, json, time, zlib
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from . import data as D
from . import intervention as I
from . import simulator as SIM
from .models import CVAETwin, ActionResidualTwin, train_cvae
from .mechanism import GaussMLP, train_gauss
from .conformal import ConformalGate
from .control import DOSE_GRID, twin_controller, pid_controller, glycaemic_metrics

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
LO = D.CONTEXT * 3
build_cohort = SIM.build_cohort
simulate_closed_loop = SIM.simulate_closed_loop


def use_uva():
    global build_cohort, simulate_closed_loop
    from . import uva
    build_cohort = uva.build_cohort
    simulate_closed_loop = uva.simulate_closed_loop
    I.simulate_closed_loop = uva.simulate_closed_loop


# ------------------------------------------------------------------ risk

def bg_risk(g):
    """Kovatchev blood-glucose risk, symmetric in hypo- and hyperglycaemia."""
    g = np.clip(g, 20.0, 600.0)
    f = 1.509 * (np.log(g) ** 1.084 - 5.381)
    return 10.0 * f ** 2


# ------------------------------------------------------------------ true counterfactual queries

def make_queries(records, n_days, seed, per_patient, min_g=140.0):
    """Ground-truth counterfactual trajectories for every dose in DOSE_GRID.

    Each held-out patient is simulated for n_days with the usual meal therapy; at a
    chosen decision step s the extra dose d is the only difference between runs, and
    every run uses the same random stream, so the meals, boluses and sensor noise are
    identical across doses."""
    qs = []
    for k, rec in enumerate(records):
        pseed = (seed * 15485863 + k * 7919 + 17) % 2 ** 32

        def run(s_q=None, d=0.0):
            def ctrl(hg, hi, hc, s):
                return (d if s == s_q else 0.0), False
            return simulate_closed_loop(rec["params"], n_days, np.random.default_rng(pseed), ctrl)

        base = run()
        n = len(base["glucose"])
        steps = np.arange(48, n - 2 * D.HORIZON, D.DECISION_PERIOD)
        elig = [s for s in steps if base["glucose"][s - 1] >= min_g]
        rng = np.random.default_rng(pseed + 1)
        pick = list(rng.permutation(elig)[:per_patient]) if elig else []
        if len(pick) < per_patient:
            rest = [s for s in steps if s not in pick]
            pick += list(rng.permutation(rest)[:per_patient - len(pick)])
        pid_ctrl = pid_controller(rec["params"])
        for s in sorted(int(x) for x in pick):
            g, i, c = base["glucose"], base["insulin"], base["carbs"]
            X, T = [], []
            for d in DOSE_GRID:
                fut_i = i[s:s + D.HORIZON].copy(); fut_i[0] += d
                X.append(D.encode_context(g[s - D.CONTEXT:s], i[s - D.CONTEXT:s], c[s - D.CONTEXT:s],
                                          fut_i, c[s:s + D.HORIZON]))
                tr = base if d == 0 else run(s, float(d))
                T.append(tr["truth"][s:s + 2 * D.HORIZON])          # four hours: the twin sees the first two
            pid_d, _ = pid_ctrl(g[:s], i[:s], c[:s], s)
            qs.append(dict(X=np.asarray(X, np.float32), truth=np.asarray(T, np.float32), pid=rec["pid"],
                           g_now=float(g[s - 1]), pid_dose=float(pid_d)))
    return qs


@torch.no_grad()
def predict_traj(model, X, n_samples=32):
    s = model.sample(torch.as_tensor(X), n_samples=n_samples, include_obs_noise=False)
    return D.denorm(s.numpy())                          # (S, B, H)


def decision_metrics(model, qs, admit=None):
    """admit: list of boolean arrays (one per query, over DOSE_GRID) or None.
    Ranking and regret are scored on the two hours the twin predicts; hypo4 and regret4 on four hours,
    which includes the tail of the insulin action that falls beyond the twin's horizon."""
    H = D.HORIZON
    rho, regret, hypo, regret4, hypo4, dose, pred_err = [], [], [], [], [], [], []
    for j, q in enumerate(qs):
        tr = predict_traj(model, q["X"])
        r_pred = bg_risk(tr).mean(axis=(0, 2))
        r_true = bg_risk(q["truth"][:, :H]).mean(axis=1)
        r_true4 = bg_risk(q["truth"]).mean(axis=1)
        if np.std(r_true) > 1e-9 and np.std(r_pred) > 1e-9:
            rho.append(spearmanr(r_pred, r_true)[0])
        ok = np.ones(len(DOSE_GRID), bool) if admit is None else admit[j]
        cand = np.where(ok)[0]
        ch = cand[np.argmin(r_pred[cand])]
        regret.append(float(r_true[ch] - r_true.min()))
        regret4.append(float(r_true4[ch] - r_true4.min()))
        hypo.append(float(q["truth"][ch, :H].min() < 70.0))
        hypo4.append(float(q["truth"][ch].min() < 70.0))
        dose.append(float(DOSE_GRID[ch]))
        pred_err.append(np.abs(tr.mean(0).min(axis=1) - q["truth"][:, :H].min(axis=1)))
    return dict(spearman=float(np.nanmean(rho)) if rho else float("nan"), regret=float(np.mean(regret)),
                hypo_rate=float(np.mean(hypo)), regret4=float(np.mean(regret4)), hypo4_rate=float(np.mean(hypo4)),
                mean_dose=float(np.mean(dose)), min_err=float(np.mean(np.concatenate(pred_err))))


def reference_metrics(qs):
    """Oracle, no extra insulin and the PID fallback (rounded to the dose grid)."""
    out = {}
    for name in ("oracle", "zero", "pid", "max_dose"):
        reg, hyp, reg4, hyp4 = [], [], [], []
        for q in qs:
            r_true = bg_risk(q["truth"][:, :D.HORIZON]).mean(axis=1)
            r_true4 = bg_risk(q["truth"]).mean(axis=1)
            if name == "oracle":
                j = int(np.argmin(r_true))
            elif name == "zero":
                j = 0
            elif name == "max_dose":
                j = len(DOSE_GRID) - 1
            else:
                j = int(np.argmin(np.abs(DOSE_GRID - q["pid_dose"])))
            reg.append(float(r_true[j] - r_true.min())); hyp.append(float(q["truth"][j, :D.HORIZON].min() < 70.0))
            reg4.append(float(r_true4[j] - r_true4.min())); hyp4.append(float(q["truth"][j].min() < 70.0))
        out[name] = dict(regret=float(np.mean(reg)), hypo_rate=float(np.mean(hyp)),
                         regret4=float(np.mean(reg4)), hypo4_rate=float(np.mean(hyp4)))
    return out


# ------------------------------------------------------------------ gates

def feat(X):
    return np.column_stack([I.ActionSupportGate.summarise(X), I.ActionSupportGate.query_dose(X)])


class ScoreGate:
    """Admits a query when its suspicion score is at most `tau`."""

    def __init__(self, score_fn):
        self.score_fn = score_fn; self.tau = None

    def calibrate(self, Xq, admit_rate):
        s = self.score_fn(Xq)
        self.tau = float(np.quantile(s, admit_rate))
        return self

    def admissible(self, X):
        return self.score_fn(X) <= self.tau


def mahalanobis_score(Xtr):
    F = feat(Xtr); mu = F.mean(0); P = np.linalg.pinv(np.cov(F.T) + 1e-6 * np.eye(F.shape[1]))
    def f(X):
        d = feat(X) - mu
        return np.einsum("ij,jk,ik->i", d, P, d)
    return f


def knn_distance_score(Xtr, k=50):
    F = feat(Xtr); sc = F.std(0) + 1e-6
    nn_ = NearestNeighbors(n_neighbors=k).fit(F / sc)
    def f(X):
        return nn_.kneighbors(feat(X) / sc)[0][:, -1]
    return f


def ensemble_score(members, n_samples=16):
    def f(X):
        ends = [predict_traj(m, X, n_samples).mean(0).min(axis=1) for m in members]
        return np.std(np.stack(ends), axis=0)
    return f


def width_score(model, gate):
    def f(X):
        lo, _, hi = gate.interval(model, X)
        return hi - lo
    return f


def support_score(sup):
    def f(X):
        return -sup.support(X)                 # less support = more suspicious
    return f


# ------------------------------------------------------------------ X4

@torch.no_grad()
def latent_diagnostics(model, X, Y):
    mu, logvar = model.encode(torch.as_tensor(X), torch.as_tensor(Y))
    kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).mean(0).numpy()
    dose = I.ActionSupportGate.query_dose(X) + X[:, LO + 1:LO + D.HORIZON].sum(1) * D.I_SCALE
    Z = mu.numpy()
    n = len(Z); cut = int(0.7 * n)
    reg = RidgeCV(alphas=(0.1, 1.0, 10.0)).fit(Z[:cut], dose[:cut])
    r2 = float(reg.score(Z[cut:], dose[cut:]))
    return dict(active_units=int((kl > 0.01).sum()), kl_total=float(kl.sum()), dose_r2=r2)


# ------------------------------------------------------------------ one seed

def mix(Xo, Yo, Xi, Yi, f, seed):
    if f <= 0:
        return Xo, Yo
    rng = np.random.default_rng(seed + 31)
    n = len(Xo); m = int(round(f * n))
    keep = rng.choice(n, n - m, replace=False)
    take = rng.choice(len(Xi), m, replace=len(Xi) < m)
    return np.concatenate([Xo[keep], Xi[take]]), np.concatenate([Yo[keep], Yi[take]])


def fit(kind, X, Y, E, seed):
    torch.manual_seed(seed)
    if kind == "cvae":
        return train_cvae(CVAETwin(), X, Y, epochs=E, seed=seed)
    if kind == "ar_twin":
        return train_cvae(ActionResidualTwin(), X, Y, epochs=E, seed=seed)
    return train_gauss(GaussMLP(), X, Y, E, seed)


def run_seed(seed, cfg):
    t0 = time.time()
    cohort = build_cohort(seed, patients_per_site=cfg["patients_per_site"], n_days=cfg["n_days"])
    train, calib, test = D.split_by_patient(cohort, seed)
    true_s = float(np.mean([r["params"].true_s_ins for r in test]))
    Xo, Yo, _ = D.pack(train)
    Xi, Yi, _ = D.pack(I.build_interventional_cohort(train, cfg["n_days"], seed, state_independent=True))
    Xc, Yc, _ = D.pack(calib)
    Xte, _, _ = D.pack(test)
    probe = Xte[:cfg["probe_n"]]
    E = cfg["epochs"]
    out = dict(seed=seed, true_sensitivity=true_s, n_train_windows=int(len(Xo)))
    qs = make_queries(test, cfg["query_days"], seed, cfg["queries_per_patient"])
    qs_cal = make_queries(calib, cfg["query_days"], seed + 500, cfg["queries_per_patient"])
    out["n_queries"] = len(qs)
    out["reference"] = reference_metrics(qs)

    # ---------------- X1 + X2: mixing curve with decision quality
    models = {}
    x1 = {}
    for f in cfg["fractions"]:
        Xm, Ym = mix(Xo, Yo, Xi, Yi, f, seed)
        for kind in cfg["kinds"]:
            m = fit(kind, Xm, Ym, E, seed)
            ratio = float(I.dose_response_slope(m, probe).mean() / true_s)
            x1[f"{kind}|{f}"] = dict(ratio=ratio, **decision_metrics(m, qs))
            if kind == "cvae" and f in (0.0, 1.0):
                models[f] = m
    out["mixing"] = x1

    # ---------------- X4: latent diagnostics
    sub = np.random.default_rng(seed).choice(len(Xo), min(4000, len(Xo)), replace=False)
    subi = np.random.default_rng(seed).choice(len(Xi), min(4000, len(Xi)), replace=False)
    out["latent"] = dict(observational=latent_diagnostics(models[0.0], Xo[sub], Yo[sub]),
                         randomised=latent_diagnostics(models[1.0], Xi[subi], Yi[subi]))

    # ---------------- X3: gates for the observational CVAE twin
    twin = models[0.0]
    members = [twin] + [fit("cvae", Xo, Yo, E, 1000 * seed + j) for j in range(1, cfg["ensemble"])]
    cgate = ConformalGate(alpha=0.10).fit(twin, Xc, Yc)
    sup = I.ActionSupportGate(k=50, min_support=0.05).fit(Xo)
    scores = {"knn_support": support_score(sup), "mahalanobis": mahalanobis_score(Xo),
              "knn_distance": knn_distance_score(Xo), "ensemble": ensemble_score(members),
              "conformal_width": width_score(twin, cgate)}
    Xq_cal = np.concatenate([q["X"] for q in qs_cal])
    admit_rate = float(sup.admissible(Xq_cal).mean())
    gates = {"knn_support": sup}
    for name in ("mahalanobis", "knn_distance", "ensemble", "conformal_width"):
        gates[name] = ScoreGate(scores[name]).calibrate(Xq_cal, admit_rate)

    Xq = np.concatenate([q["X"] for q in qs])
    Tq = np.concatenate([q["truth"][:, :D.HORIZON] for q in qs])
    pred_min = predict_traj(twin, Xq, 48).mean(0).min(axis=1)
    err = np.abs(pred_min - Tq.min(axis=1))
    big = err > cfg["big_err"]
    danger = (pred_min >= 70) & (Tq.min(axis=1) < 70)          # twin says safe, truth goes low
    x3 = dict(admit_rate_calib=admit_rate, big_err_rate=float(big.mean()), danger_rate=float(danger.mean()),
              per_query=dict(err=err.round(2).tolist(), danger=danger.astype(int).tolist(),
                             dose=I.ActionSupportGate.query_dose(Xq).round(2).tolist()))
    nD = len(DOSE_GRID)
    for name, fn in scores.items():
        s = fn(Xq)
        adm = gates[name].admissible(Xq)
        res = dict(auroc_big=float(roc_auc_score(big, s)) if 0 < big.sum() < len(big) else float("nan"),
                   auroc_danger=float(roc_auc_score(danger, s)) if 0 < danger.sum() < len(danger) else float("nan"),
                   admit_rate_test=float(adm.mean()),
                   err_admitted=float(err[adm].mean()) if adm.any() else float("nan"),
                   danger_admitted=float(danger[adm].mean()) if adm.any() else float("nan"))
        admit = [adm[j * nD:(j + 1) * nD] | (np.arange(nD) == 0) for j in range(len(qs))]   # zero dose always allowed
        res.update({f"gated_{k}": v for k, v in decision_metrics(twin, qs, admit).items()})
        x3[name] = res
        x3["per_query"][name] = np.asarray(s, float).round(4).tolist()
    x3["ungated"] = decision_metrics(twin, qs)

    # closed loop: conformal gate plus each support gate
    loop = {}
    chosen = test[:cfg["loop_patients"]]
    arms = {"ungated": (None, None), "conformal_only": (cgate, None)}
    arms.update({f"conformal+{k}": (cgate, g) for k, g in gates.items()})
    for arm, (cg, sg) in arms.items():
        per = []
        for rec in chosen:
            rng = np.random.default_rng(zlib.crc32(repr((seed, rec["pid"], "ext")).encode()))
            ctrl = twin_controller(twin, rec["params"], cg, support=sg, n_samples=cfg["loop_samples"])
            per.append(glycaemic_metrics(simulate_closed_loop(rec["params"], cfg["loop_days"], rng, ctrl,
                                                              exercise=False, decision_period=6)))
        loop[arm] = {k: float(np.mean([p[k] for p in per])) for k in ("tbr", "tbr54", "tir", "tar", "total_correction", "abstain_rate")}
    per = []
    for rec in chosen:
        rng = np.random.default_rng(zlib.crc32(repr((seed, rec["pid"], "ext")).encode()))
        per.append(glycaemic_metrics(simulate_closed_loop(rec["params"], cfg["loop_days"], rng,
                                                          pid_controller(rec["params"]), exercise=False, decision_period=6)))
    loop["pid"] = {k: float(np.mean([p[k] for p in per])) for k in ("tbr", "tbr54", "tir", "tar", "total_correction", "abstain_rate")}
    x3["loop"] = loop
    out["gates"] = x3
    out["seconds"] = round(time.time() - t0)
    print(f"  seed {seed} done in {out['seconds']}s", flush=True)
    return out


CFG = dict(patients_per_site=12, n_days=10, epochs=30, probe_n=500, fractions=(0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
           kinds=("cvae", "ar_twin", "gauss_mlp"), ensemble=5, query_days=1, queries_per_patient=10,
           big_err=30.0, loop_patients=6, loop_days=3, loop_samples=24)
CFG_UVA = dict(CFG, patients_per_site=10, queries_per_patient=12)
QUICK = dict(CFG, patients_per_site=5, n_days=3, epochs=2, probe_n=100, fractions=(0.0, 1.0), ensemble=2,
             queries_per_patient=3, loop_patients=1, loop_days=1, loop_samples=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", choices=("main", "uva"), default="main")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.sim == "uva":
        use_uva()
    cfg = QUICK if a.quick else (CFG_UVA if a.sim == "uva" else CFG)
    if a.quick and a.sim == "uva":
        cfg = dict(cfg, patients_per_site=5)
    lo, hi = (int(x) for x in a.seeds.split("-")) if "-" in a.seeds else (int(a.seeds), int(a.seeds))
    out = a.out or str(ROOT / "results" / f"extension_{a.sim}.json")
    print(f"extension on {a.sim}; config {cfg}", flush=True)
    runs = []
    for s in range(lo, hi + 1):
        runs.append(run_seed(s, cfg))
        json.dump(dict(simulator=a.sim, config={k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
                       runs=runs), open(out, "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
