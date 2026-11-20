"""
E6  Does the effect-recovery failure generalise beyond the CVAE?

Reviewers of a CVAE result will ask whether the finding is about CVAEs or about
generative twins trained on care records. This experiment answers that by
putting four further model families through the E1 protocol (same cohorts,
same splits, same seeds, same probe windows, same true insulin effect):

    cvae          conditional VAE twin (as in E1)
    ar_twin       action-residual twin (as in E1)
    point_mlp     deterministic MLP (as in E1)
    gauss_mlp     heteroscedastic Gaussian MLP: probabilistic, no latent
    transformer   Transformer encoder with a Gaussian head
    diffusion     conditional DDPM twin, DDIM sampler

each trained on observational, randomised-dose and titrated-dose records. For
every model it reports the share of the true insulin effect recovered, the
forecasting RMSE, and the split-conformal coverage of the two-hour glucose
minimum (calibrated and tested on routine-care windows, as in E3).

The two regimes separate the two causes named in the paper: if a model
recovers the effect from randomised data but not from observational data, the
problem is the data (confounding and lack of action support); if it fails on
randomised data too, the problem is the architecture.

    python -m genai_dt.generality --seeds 8 --out results/generality.json
    python -m genai_dt.generality --quick --seeds 1 --out results/generality_quick.json

The Gaussian MLP, Transformer and diffusion twin follow the fixed recipes of
the companion benchmark (GenAI_DT_Glucose, paper1/p1_advanced.py), resized to
this study's 5-minute grid. None of them is tuned.
"""
from __future__ import annotations

import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn

from . import data as D
from .simulator import build_cohort
from .models import (CVAETwin, ActionResidualTwin, PointMLP, mlp,
                     train_cvae, train_point)
from .conformal import ConformalGate
from .intervention import build_interventional_cohort

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

K, H = D.CONTEXT, D.HORIZON
ACT = D.CONTEXT * 3          # column of the first planned dose (the decision dose)


# ------------------------------------------------------------------ models

class GaussTwin(nn.Module):
    """Heteroscedastic Gaussian MLP: a probabilistic twin without a latent."""

    def __init__(self, hidden=128):
        super().__init__()
        self.net = mlp([D.CTX_DIM, hidden, hidden, 2 * H])

    def forward(self, x):
        m, ls = self.net(x).chunk(2, -1)
        return m, ls.clamp(-6, 2)

    @torch.no_grad()
    def sample(self, x, n_samples=32, include_obs_noise=True):
        m, ls = self(x)
        if not include_obs_noise:
            return m.unsqueeze(0).expand(n_samples, *m.shape)
        return m.unsqueeze(0) + ls.exp().unsqueeze(0) * torch.randn(n_samples, *m.shape)


class TransformerTwin(GaussTwin):
    """Transformer encoder over the history (glucose, insulin, carbs per step) plus the
    planned inputs; Gaussian head, independent across the horizon."""

    def __init__(self, d=48, heads=4, layers=2):
        nn.Module.__init__(self)
        self.inp = nn.Linear(3, d)
        self.pos = nn.Parameter(torch.randn(1, K, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = mlp([2 * d + 2 * H, 128, 2 * H])

    def forward(self, x):
        seq = torch.stack([x[:, :K], x[:, K:2 * K], x[:, 2 * K:3 * K]], -1)
        h = self.enc(self.inp(seq) + self.pos)
        m, ls = self.head(torch.cat([h[:, -1], h.mean(1), x[:, 3 * K:]], -1)).chunk(2, -1)
        return m, ls.clamp(-6, 2)


class DiffusionTwin(nn.Module):
    """Conditional DDPM over the two-hour future, MLP noise predictor, cosine schedule,
    DDIM sampler. `scale` rescales the target to unit variance per step."""

    def __init__(self, scale, T=50, hidden=128):
        super().__init__()
        self.T = T
        t = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
        ab = f / f[0]
        betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
        self.register_buffer("ab", torch.cumprod(1 - betas, 0).float())
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("freq", torch.exp(-np.log(1000.0) * torch.arange(8) / 8).float())
        self.net = mlp([H + D.CTX_DIM + 16, hidden, hidden, hidden, H])

    def temb(self, t):
        a = t.float()[:, None] / self.T * 1000 * self.freq[None]
        return torch.cat([a.sin(), a.cos()], -1)

    def eps(self, yt, t, x):
        return self.net(torch.cat([yt, x, self.temb(t)], -1))

    def loss(self, x, y):
        y0 = y / self.scale
        t = torch.randint(0, self.T, (len(y0),))
        ab = self.ab[t][:, None]
        e = torch.randn_like(y0)
        return ((self.eps(ab.sqrt() * y0 + (1 - ab).sqrt() * e, t, x) - e) ** 2).mean()

    @torch.no_grad()
    def sample(self, x, n_samples=32, include_obs_noise=True, steps=15, eta=1.0):
        # include_obs_noise is accepted for interface compatibility; diffusion samples
        # are draws from the full predictive distribution either way.
        B = len(x)
        xr = x.unsqueeze(0).expand(n_samples, *x.shape).reshape(-1, x.shape[-1])
        y = torch.randn(len(xr), H)
        ts = torch.linspace(self.T - 1, 0, steps).round().long()
        for j, t in enumerate(ts):
            ab_t = self.ab[t]
            ab_p = self.ab[ts[j + 1]] if j + 1 < steps else torch.tensor(1.0)
            e = self.eps(y, torch.full((len(xr),), int(t)), xr)
            y0 = ((y - (1 - ab_t).sqrt() * e) / ab_t.sqrt()).clamp(-6, 6)
            sig = eta * ((1 - ab_p) / (1 - ab_t) * (1 - ab_t / ab_p)).clamp(min=0).sqrt()
            y = ab_p.sqrt() * y0 + (1 - ab_p - sig ** 2).clamp(min=0).sqrt() * e
            if j + 1 < steps:
                y = y + sig * torch.randn_like(y)
        return (y * self.scale).reshape(n_samples, B, H)


class PointAsTwin(nn.Module):
    """Gives a deterministic regressor the `sample` interface (all samples equal the mean)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    @torch.no_grad()
    def sample(self, x, n_samples=32, include_obs_noise=True):
        m = self.net(x)
        return m.unsqueeze(0).expand(n_samples, *m.shape)


def fit(model, X, Y, loss_fn, epochs, seed, lr=2e-3, bs=256, clip=1.0):
    """One-cycle AdamW loop shared by the new models (same recipe as the benchmark)."""
    g = torch.Generator().manual_seed(seed)
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * ((len(X) + bs - 1) // bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=min(0.3, max(0.1, 3.0 / steps)))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for b in range(0, len(X), bs):
            i = perm[b:b + bs]
            loss = loss_fn(model, X[i], Y[i])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); sched.step()
    model.eval()
    return model


def gauss_loss(model, x, y):
    m, ls = model(x)
    return (ls + 0.5 * ((y - m) / ls.exp()) ** 2).sum(-1).mean()


def train_model(name, X, Y, seed, cfg):
    torch.manual_seed(seed)
    if name == "cvae":
        return train_cvae(CVAETwin(), X, Y, epochs=cfg["epochs"], seed=seed)
    if name == "ar_twin":
        return train_cvae(ActionResidualTwin(), X, Y, epochs=cfg["epochs"], seed=seed)
    if name == "point_mlp":
        return PointAsTwin(train_point(PointMLP(), X, Y, epochs=cfg["epochs"], seed=seed))
    if name == "gauss_mlp":
        return fit(GaussTwin(), X, Y, gauss_loss, cfg["epochs"], seed)
    if name == "transformer":
        return fit(TransformerTwin(), X, Y, gauss_loss, cfg["epochs"], seed, lr=1e-3)
    if name == "diffusion":
        return fit(DiffusionTwin(Y.std(0) + 1e-3), X, Y, lambda m, x, y: m.loss(x, y),
                   cfg["diff_epochs"], seed)
    raise ValueError(name)


MODELS = ("cvae", "ar_twin", "point_mlp", "gauss_mlp", "transformer", "diffusion")


# ------------------------------------------------------------------ measurements

def effect_slope(model, X, doses=(0.0, 0.5, 1.0, 1.5, 2.0), n_samples=32, crn_seed=1234):
    """Believed glucose fall per unit of insulin [mg/dL/U] at the end of the horizon,
    per probe window. As intervention.dose_response_slope, but every dose is sampled
    with the same random numbers (common random numbers), so the slope of a sampled
    model is not drowned in sampling noise. For the CVAE this changes the variance of
    the estimate, not its expectation."""
    ends = []
    for d in doses:
        Xd = X.copy()
        Xd[:, ACT] = d / D.I_SCALE
        torch.manual_seed(crn_seed)
        s = model.sample(torch.as_tensor(Xd), n_samples=n_samples, include_obs_noise=False)
        ends.append(D.denorm(s.mean(0).numpy())[:, -1])
    E = np.stack(ends)
    dv = np.asarray(doses, dtype=np.float64)
    dc = dv - dv.mean()
    return -(dc[:, None] * (E - E.mean(axis=0))).sum(axis=0) / (dc ** 2).sum()


def mean_forecast_rmse(model, X, Y, n_samples=32, batch=2048):
    out = []
    with torch.no_grad():
        for b in range(0, len(X), batch):
            out.append(model.sample(torch.as_tensor(X[b:b + batch]), n_samples=n_samples).mean(0).numpy())
    e = D.denorm(np.concatenate(out)) - D.denorm(Y)
    return float(np.sqrt((e ** 2).mean()))


# ------------------------------------------------------------------ driver

def run_seed(seed, cfg, models=MODELS):
    t0 = time.time()
    # identical cohort, split and training sets to experiments.run_seed
    cohort = build_cohort(seed, patients_per_site=cfg["patients_per_site"], n_days=cfg["n_days"])
    train, calib, test = D.split_by_patient(cohort, seed)
    true_s = float(np.mean([r["params"].true_s_ins for r in test]))
    Xo, Yo, _ = D.pack(train)
    Xi, Yi, _ = D.pack(build_interventional_cohort(train, cfg["n_days"], seed, state_independent=True))
    Xt, Yt, _ = D.pack(build_interventional_cohort(train, cfg["n_days"], seed, state_independent=False))
    Xc, Yc, _ = D.pack(calib)
    Xte, Yte, _ = D.pack(test)
    probe = Xte[:cfg["probe_n"]]
    datasets = {"observational": (Xo, Yo),
                "interventional_randomised": (Xi, Yi),
                "interventional_titrated": (Xt, Yt)}

    res = {}
    for dname, (X, Y) in datasets.items():
        for mname in models:
            t = time.time()
            m = train_model(mname, X, Y, seed, cfg)
            sl = effect_slope(m, probe, n_samples=cfg["slope_samples"])
            row = dict(slope_mean=float(sl.mean()), slope_sd=float(sl.std()),
                       ratio=float(sl.mean() / true_s),
                       share_wrong_sign=float((sl < 0).mean()),
                       rmse=mean_forecast_rmse(m, Xte, Yte))
            if mname != "point_mlp":        # a deterministic model has no interval to calibrate
                gate = ConformalGate(alpha=cfg["alpha"]).fit(m, Xc, Yc)
                cov, width = gate.coverage(m, Xte, Yte)
                row.update(conformal_coverage=cov, conformal_width=width)
            row["seconds"] = round(time.time() - t, 1)
            res[f"{dname}|{mname}"] = row
            print(f"  seed {seed} {dname:26s} {mname:12s} ratio={row['ratio']:6.2f} "
                  f"rmse={row['rmse']:5.1f} cov={row.get('conformal_coverage', float('nan')):.3f} "
                  f"({row['seconds']}s)", flush=True)
    print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return dict(seed=seed, true_sensitivity=true_s, e6=res,
                n_windows=dict(observational=len(Xo), randomised=len(Xi), titrated=len(Xt),
                               calib=len(Xc), test=len(Xte)))


CFG_FULL = dict(patients_per_site=12, n_days=10, epochs=30, diff_epochs=40, alpha=0.10,
                probe_n=500, slope_samples=32)
CFG_QUICK = dict(patients_per_site=5, n_days=4, epochs=3, diff_epochs=3, alpha=0.10,
                 probe_n=100, slope_samples=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default=os.path.join(OUT, "generality.json"))
    a = ap.parse_args()
    cfg = CFG_QUICK if a.quick else CFG_FULL
    models = tuple(a.models.split(","))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    print(f"config: {cfg}  models: {models}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(s, cfg, models))
        with open(a.out, "w") as f:      # written after every seed, so a partial run is usable
            json.dump(dict(config=cfg, models=list(models), runs=runs), f, indent=1)
    print(f"wrote {a.out} ({len(runs)} seeds)")


if __name__ == "__main__":
    main()
