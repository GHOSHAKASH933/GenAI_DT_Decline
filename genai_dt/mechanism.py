"""
Paper 2 supplementary experiments on the main simulator.

M1  Why does the generative twin under-learn the dose effect?
    Effect recovery across KL weights, latent sizes, a Gaussian MLP with no
    latent, and a deep ensemble of deterministic MLPs, on observational and
    randomised training data.
M2  Can standard causal reweighting rescue the observational twin?
    Inverse-propensity-weighted training (stabilised, clipped weights) on
    observational and titrated data; reports effective sample size and the
    smallest propensity so that positivity failures are visible.
M3  Gate sensitivity: closed-loop outcomes of the dual-gated observational
    twin as alpha, k and the support threshold vary one at a time.
"""
from __future__ import annotations
import argparse, json, time, zlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from . import data as D
from .models import CVAETwin, ActionResidualTwin, PointMLP, train_cvae, train_point, mlp
from .simulator import build_cohort, simulate_closed_loop
from .intervention import build_interventional_cohort, ActionSupportGate, dose_response_slope
from .conformal import ConformalGate
from .control import twin_controller, pid_controller, glycaemic_metrics

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


class GaussMLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = mlp([D.CTX_DIM, hidden, hidden, 2 * D.HORIZON])

    def forward(self, x):
        m, ls = self.net(x).chunk(2, -1)
        return m, ls.clamp(-6, 2)

    @torch.no_grad()
    def sample(self, x, n_samples=32, include_obs_noise=True):
        m, ls = self(x)
        e = torch.randn(n_samples, *m.shape) if include_obs_noise else 0.0
        return m.unsqueeze(0) + ls.exp().unsqueeze(0) * e


def train_gauss(model, X, Y, epochs, seed, bs=256, lr=2e-3):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for b in range(0, len(X), bs):
            i = perm[b:b + bs]
            m, ls = model(X[i])
            loss = (ls + 0.5 * ((Y[i] - m) / ls.exp()) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


class PointWrap:
    """Gives deterministic models (or an ensemble of them) a .sample method."""

    def __init__(self, members):
        self.members = members

    @torch.no_grad()
    def sample(self, x, n_samples=32, include_obs_noise=False):
        m = torch.stack([f(x) for f in self.members]).mean(0)
        return m.unsqueeze(0).expand(n_samples, *m.shape)


def ratio(model, probe, true_s):
    return float(dose_response_slope(model, probe).mean() / true_s)


# ------------------------------------------------------------- M2 helpers

BINS = np.array([0.25, 1.0, 2.0])


def ipw_weights(X, clip=(0.5, 99.5)):
    z = ActionSupportGate.summarise(X)
    z = (z - z.mean(0)) / (z.std(0) + 1e-6)
    a = np.digitize(ActionSupportGate.query_dose(X), BINS)
    present = np.unique(a)
    if len(present) < 2:
        return np.ones(len(X)), dict(ess=1.0, min_prop=1.0, n_bins=int(len(present)))
    clf = LogisticRegression(max_iter=500).fit(z, a)
    P = clf.predict_proba(z)
    col = {c: j for j, c in enumerate(clf.classes_)}
    p_obs = P[np.arange(len(a)), [col[v] for v in a]]
    marg = np.array([(a == v).mean() for v in a])
    w = marg / np.maximum(p_obs, 1e-6)
    lo, hi = np.percentile(w, clip)
    w = np.clip(w, lo, hi)
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
    return w, dict(ess=float(ess), min_prop=float(p_obs.min()),
                   p01_prop=float(np.quantile(p_obs, 0.01)), n_bins=int(len(present)))


def resample(X, Y, w, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=len(X), replace=True, p=w / w.sum())
    return X[idx], Y[idx]


# ------------------------------------------------------------- one seed

def run_seed(seed, cfg):
    t0 = time.time()
    cohort = build_cohort(seed, patients_per_site=cfg["patients_per_site"], n_days=cfg["n_days"])
    train, calib, test = D.split_by_patient(cohort, seed)
    true_s = float(np.mean([r["params"].true_s_ins for r in test]))
    Xo, Yo, _ = D.pack(train)
    Xi, Yi, _ = D.pack(build_interventional_cohort(train, cfg["n_days"], seed, state_independent=True))
    Xt, Yt, _ = D.pack(build_interventional_cohort(train, cfg["n_days"], seed, state_independent=False))
    Xte, _, _ = D.pack(test)
    probe = Xte[:cfg["probe_n"]]
    E = cfg["epochs"]
    out = dict(seed=seed, true_sensitivity=true_s)

    # M1 mechanism
    m1 = {}
    for dname, (X, Y) in (("observational", (Xo, Yo)), ("randomised", (Xi, Yi))):
        for beta in cfg["betas"]:
            torch.manual_seed(seed)
            m = train_cvae(CVAETwin(), X, Y, epochs=E, seed=seed, beta=beta)
            m1[f"{dname}|cvae_beta{beta}"] = ratio(m, probe, true_s)
        for z in cfg["zdims"]:
            torch.manual_seed(seed)
            m = train_cvae(CVAETwin(z_dim=z), X, Y, epochs=E, seed=seed)
            m1[f"{dname}|cvae_z{z}"] = ratio(m, probe, true_s)
        torch.manual_seed(seed)
        m1[f"{dname}|gauss_mlp"] = ratio(train_gauss(GaussMLP(), X, Y, E, seed), probe, true_s)
        members = []
        for j in range(cfg["ensemble"]):
            torch.manual_seed(1000 * seed + j)
            members.append(train_point(PointMLP(), X, Y, epochs=E, seed=1000 * seed + j))
        m1[f"{dname}|ensemble"] = ratio(PointWrap(members), probe, true_s)
        m1[f"{dname}|single_mlp"] = ratio(PointWrap(members[:1]), probe, true_s)
        # how much do ensemble members disagree about the effect?
        per = [ratio(PointWrap([f]), probe, true_s) for f in members]
        m1[f"{dname}|ensemble_member_sd"] = float(np.std(per))
    out["mechanism"] = m1

    # M2 inverse-propensity weighting
    m2 = {}
    for dname, (X, Y) in (("observational", (Xo, Yo)), ("titrated", (Xt, Yt))):
        w, diag = ipw_weights(X)
        Xw, Yw = resample(X, Y, w, seed)
        torch.manual_seed(seed)
        mm = train_point(PointMLP(), Xw, Yw, epochs=E, seed=seed)
        torch.manual_seed(seed)
        cv = train_cvae(CVAETwin(), Xw, Yw, epochs=E, seed=seed)
        torch.manual_seed(seed)
        mm0 = train_point(PointMLP(), X, Y, epochs=E, seed=seed)
        m2[dname] = dict(diag, mlp_ipw=ratio(PointWrap([mm]), probe, true_s),
                         mlp_unweighted=ratio(PointWrap([mm0]), probe, true_s),
                         cvae_ipw=ratio(cv, probe, true_s),
                         dose_share_zero=float((ActionSupportGate.query_dose(X) < 0.25).mean()))
    out["ipw"] = m2

    # M3 gate sensitivity (observational CVAE twin, both gates)
    torch.manual_seed(seed)
    twin = train_cvae(CVAETwin(), Xo, Yo, epochs=E, seed=seed)
    Xc, Yc, _ = D.pack(calib)
    gates = {a: ConformalGate(alpha=a).fit(twin, Xc, Yc) for a in cfg["alphas"]}
    variants = {"default": (0.10, 50, 0.05)}
    for a in cfg["alphas"]:
        if a != 0.10: variants[f"alpha={a}"] = (a, 50, 0.05)
    for k in cfg["ks"]:
        if k != 50: variants[f"k={k}"] = (0.10, k, 0.05)
    for s in cfg["mins"]:
        if s != 0.05: variants[f"min_support={s}"] = (0.10, 50, s)
    chosen = test[:cfg["loop_patients"]]
    m3 = {}
    for name, (a, k, s) in variants.items():
        sup = ActionSupportGate(k=k, min_support=s).fit(Xo)
        per = []
        for rec in chosen:
            rng = np.random.default_rng(zlib.crc32(repr((seed, rec["pid"], "sens")).encode()))
            ctrl = twin_controller(twin, rec["params"], gates[a], support=sup, n_samples=cfg["loop_samples"])
            per.append(glycaemic_metrics(simulate_closed_loop(rec["params"], cfg["loop_days"], rng, ctrl,
                                                              exercise=False, decision_period=6)))
        m3[name] = {key: float(np.mean([p[key] for p in per]))
                    for key in ("tbr", "tir", "tar", "total_correction", "abstain_rate")}
    per = []
    for rec in chosen:
        rng = np.random.default_rng(zlib.crc32(repr((seed, rec["pid"], "sens")).encode()))
        per.append(glycaemic_metrics(simulate_closed_loop(rec["params"], cfg["loop_days"], rng,
                                                          pid_controller(rec["params"]), exercise=False,
                                                          decision_period=6)))
    m3["pid_reference"] = {key: float(np.mean([p[key] for p in per]))
                           for key in ("tbr", "tir", "tar", "total_correction", "abstain_rate")}
    out["gate_sensitivity"] = m3
    out["seconds"] = round(time.time() - t0)
    print(f"  seed {seed} done in {out['seconds']}s", flush=True)
    return out


CFG = dict(patients_per_site=12, n_days=10, epochs=30, probe_n=500, betas=(0.05, 0.1, 0.5, 1.0),
           zdims=(4, 32), ensemble=5, alphas=(0.05, 0.10, 0.20), ks=(20, 50, 100),
           mins=(0.02, 0.05, 0.10), loop_patients=6, loop_days=3, loop_samples=24)
QUICK = dict(CFG, patients_per_site=5, n_days=4, epochs=3, probe_n=100, betas=(0.5,), zdims=(4,),
             ensemble=2, alphas=(0.10, 0.20), ks=(50,), mins=(0.05,), loop_patients=2, loop_days=1,
             loop_samples=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=0, help="first seed; lets a run be split across processes")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "mechanism.json"))
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(s, cfg))
        json.dump(dict(config={k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, runs=runs),
                  open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
