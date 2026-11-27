"""New figures for Paper 2: UVA/Padova replication, mechanism ablations, gate sensitivity."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import boot_ci

R = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "results") + "/"
OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
INK = "#1b1b1b"
C = {"obs": "#b3242b", "rand": "#1f6f8b", "tit": "#c98a1a", "ref": "#5a5a5a"}


def bar(ax, labels, vals, colors, ylabel, hline=None):
    mu = [np.mean(v) for v in vals]
    ci = [boot_ci(v) for v in vals]
    err = np.clip(np.array([[m - lo for m, (lo, hi) in zip(mu, ci)], [hi - m for m, (lo, hi) in zip(mu, ci)]]), 0, None)
    x = np.arange(len(labels))
    ax.bar(x, mu, 0.66, color=colors, edgecolor=INK, lw=0.4, yerr=err, error_kw=dict(elinewidth=0.6, capsize=2))
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right"); ax.set_ylabel(ylabel)
    if hline is not None:
        ax.axhline(hline, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=0)


def fig_uva():
    runs = json.load(open(R + "uva_results.json"))["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    combos = [("observational|cvae", "Obs. CVAE", C["obs"]), ("observational|ar_twin", "Obs. AR-Twin", C["obs"]),
              ("observational|point_mlp", "Obs. MLP", C["ref"]),
              ("interventional_titrated|cvae", "Titr. CVAE", C["tit"]), ("interventional_titrated|ar_twin", "Titr. AR-Twin", C["tit"]),
              ("interventional_randomised|cvae", "Rand. CVAE", C["rand"]), ("interventional_randomised|ar_twin", "Rand. AR-Twin", C["rand"]),
              ("interventional_randomised|point_mlp", "Rand. MLP", C["ref"])]
    bar(ax[0], [l for _, l, _ in combos], [[r["e1"][k]["ratio"] for r in runs] for k, _, _ in combos],
        [c for *_, c in combos], "Learned / true dose-response", hline=1.0)
    ax[0].set_title("(a) Effect recovery, UVA/Padova", loc="left")
    arms = [("basal_only", "Basal only"), ("pid", "PID"), ("twin_obs_ungated", "Twin, no gate"),
            ("twin_obs_conformal", "Twin + conformal"), ("twin_obs_dual", "Twin + both gates"),
            ("twin_int_dual", "AR-Twin + both gates")]
    bar(ax[1], [l for _, l in arms],
        [[np.mean([p["tbr"] for p in r["loop"]["matched"][a]]) for r in runs] for a, _ in arms],
        ["#bbbbbb", C["ref"], C["obs"], C["obs"], C["rand"], C["rand"]], "Time below 70 mg/dL (%)")
    ax[1].set_title("(b) Closed loop, UVA/Padova", loc="left")
    fig.tight_layout(); fig.savefig(OUT / "fig7_uva.png"); plt.close(fig)


def fig_mech():
    runs = json.load(open(R + "mechanism.json"))["runs"]
    keys = [k.split("|")[1] for k in runs[0]["mechanism"] if k.startswith("randomised|") and "member_sd" not in k]
    lab = {"single_mlp": "MLP", "ensemble": "Ensemble (5 MLPs)", "gauss_mlp": "Gaussian MLP"}
    def nice(k):
        if k.startswith("cvae_beta"): return f"CVAE $\\beta$={k[9:]}"
        if k.startswith("cvae_z"): return f"CVAE $d_z$={k[6:]}"
        return lab.get(k, k)
    order = sorted([k for k in keys if k.startswith("cvae_beta")], key=lambda s: float(s[9:])) + \
            [k for k in keys if k.startswith("cvae_z")] + ["gauss_mlp", "single_mlp", "ensemble"]
    fig, ax = plt.subplots(figsize=(7.0, 2.8)); w = 0.38; x = np.arange(len(order))
    for j, (d, c) in enumerate((("observational", C["obs"]), ("randomised", C["rand"]))):
        vals = [[r["mechanism"][f"{d}|{k}"] for r in runs] for k in order]
        mu = [np.mean(v) for v in vals]; ci = [boot_ci(v) for v in vals]
        err = np.clip(np.array([[m - lo for m, (lo, _) in zip(mu, ci)], [hi - m for m, (_, hi) in zip(mu, ci)]]), 0, None)
        ax.bar(x + (j - 0.5) * w, mu, w, color=c, edgecolor=INK, lw=0.4, yerr=err,
               error_kw=dict(elinewidth=0.6, capsize=1.5), label=f"{d} data")
    ax.axhline(1, color=INK, lw=0.7, ls=(0, (4, 2)))
    ax.set_xticks(x); ax.set_xticklabels([nice(k) for k in order], rotation=30, ha="right")
    ax.set_ylabel("Learned / true dose-response"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig8_mechanism.png"); plt.close(fig)


def fig_sens():
    runs = json.load(open(R + "mechanism.json"))["runs"]
    names = list(runs[0]["gate_sensitivity"].keys())
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    cols = [C["ref"] if n == "pid_reference" else (C["rand"] if n == "default" else "#8fb8c8") for n in names]
    labels = ["PID" if n == "pid_reference" else n.replace("min_support", "$s_{min}$").replace("alpha", "$\\alpha$") for n in names]
    bar(ax[0], labels, [[r["gate_sensitivity"][n]["tbr"] for r in runs] for n in names], cols, "Time below 70 mg/dL (%)")
    bar(ax[1], labels, [[r["gate_sensitivity"][n]["total_correction"] for r in runs] for n in names], cols, "Correction insulin (U)")
    fig.tight_layout(); fig.savefig(OUT / "fig9_sensitivity.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_uva, fig_mech, fig_sens):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
    print("figures ->", OUT)
