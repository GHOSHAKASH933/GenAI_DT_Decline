"""Figures for the second-round experiments of Paper 2 (genai_dt/extension.py)."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import boot_ci

R = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "results") + "/"
EM_SRC = os.environ.get("EXT_MAIN", R + "extension_main.json")
EU_SRC = os.environ.get("EXT_UVA", R + "extension_uva.json")
OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
INK = "#1b1b1b"
COL = {"cvae": "#b3242b", "ar_twin": "#c98a1a", "gauss_mlp": "#1f6f8b"}
LAB = {"cvae": "CVAE twin", "ar_twin": "AR-Twin", "gauss_mlp": "Gaussian MLP (no latent)"}
GLAB = {"knn_support": "k-NN support\n(ours)", "mahalanobis": "Mahalanobis", "knn_distance": "k-NN distance",
        "ensemble": "Ensemble\ndisagreement", "conformal_width": "Conformal\nwidth"}
GCOL = {"knn_support": "#1f6f8b", "mahalanobis": "#7a9e3d", "knn_distance": "#6b4c9a", "ensemble": "#c98a1a",
        "conformal_width": "#b3242b"}


def load(p):
    return json.load(open(p))["runs"]


def fig_mixing(EM, EU):
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0))
    for col, (E, name) in enumerate(((EM, "Main simulator"), (EU, "UVA/Padova"))):
        fr = sorted({float(k.split("|")[1]) for k in E[0]["mixing"]})
        x = np.arange(len(fr))
        for k in LAB:
            for row, key, scale in ((0, "ratio", 1.0), (1, "regret4", 1.0)):
                v = [[r["mixing"][f"{k}|{f}"][key] * scale for r in E] for f in fr]
                mu = np.array([np.mean(a) for a in v]); ci = np.array([boot_ci(a) for a in v])
                ax[row, col].plot(x, mu, "-o", ms=3, lw=1.1, color=COL[k], label=LAB[k])
                ax[row, col].fill_between(x, ci[:, 0], ci[:, 1], color=COL[k], alpha=0.15, lw=0)
        for row in (0, 1):
            ax[row, col].set_xticks(x); ax[row, col].set_xticklabels([f"{100 * f:g}" for f in fr])
            ax[row, col].set_xlabel("Randomised windows in training data (%)")
        ax[0, col].axhline(1.0, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=0)
        ax[0, col].set_ylabel("Learned / true insulin effect"); ax[0, col].set_title(f"({'ab'[col]}) {name}", loc="left")
        orc = np.mean([r["reference"]["pid"]["regret4"] for r in E])
        ax[1, col].axhline(orc, color="#5a5a5a", lw=0.7, ls=":", zorder=0)
        ax[1, col].text(len(fr) - 1, orc, "PID dose", ha="right", va="bottom", fontsize=7, color="#5a5a5a")
        ax[1, col].set_ylabel("Four-hour regret of chosen dose"); ax[1, col].set_title(f"({'cd'[col]}) {name}", loc="left")
    ax[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig10_mixing.png"); plt.close(fig)


def fig_gates(EM, EU):
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.8))
    names = list(GLAB)
    for col, (E, name) in enumerate(((EM, "Main simulator"), (EU, "UVA/Padova"))):
        x = np.arange(len(names))
        for j, key in enumerate(("auroc_big", "auroc_danger")):
            v = [[r["gates"][g][key] for r in E] for g in names]
            mu = [np.nanmean(a) for a in v]
            ci = [boot_ci([b for b in a if np.isfinite(b)]) for a in v]
            err = np.clip(np.array([[mm - lo for mm, (lo, hi) in zip(mu, ci)], [hi - mm for mm, (lo, hi) in zip(mu, ci)]]), 0, None)
            ax[0, col].bar(x + (j - 0.5) * 0.38, mu, 0.36, yerr=err, color=[GCOL[g] for g in names],
                           alpha=1.0 if j == 0 else 0.5, edgecolor=INK, lw=0.4, error_kw=dict(elinewidth=0.6, capsize=1.5),
                           label=("large error" if j == 0 else "falsely safe"))
        ax[0, col].axhline(0.5, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=0)
        ax[0, col].set_xticks(x); ax[0, col].set_xticklabels([GLAB[g].replace("\n", " ") for g in names], rotation=30, ha="right", fontsize=6.5)
        ax[0, col].set_ylabel("AUROC"); ax[0, col].set_ylim(0, 1.05); ax[0, col].set_title(f"({'ab'[col]}) {name}: flagging", loc="left")
        arms = ["ungated", "conformal_only"] + [f"conformal+{g}" for g in names] + ["pid"]
        lbl = ["No gate", "Conformal\nonly"] + [GLAB[g].replace("\n", " ") for g in names] + ["PID"]
        v = [[r["gates"]["loop"][a]["tbr"] for r in E] for a in arms]
        mu = [np.mean(a) for a in v]; ci = [boot_ci(a) for a in v]
        err = np.clip(np.array([[mm - lo for mm, (lo, hi) in zip(mu, ci)], [hi - mm for mm, (lo, hi) in zip(mu, ci)]]), 0, None)
        cols = ["#5a5a5a", "#999999"] + [GCOL[g] for g in names] + ["#dddddd"]
        xx = np.arange(len(arms))
        ax[1, col].bar(xx, mu, 0.66, yerr=err, color=cols, edgecolor=INK, lw=0.4, error_kw=dict(elinewidth=0.6, capsize=1.5))
        ax[1, col].set_xticks(xx); ax[1, col].set_xticklabels(lbl, rotation=40, ha="right", fontsize=6.5)
        ax[1, col].set_ylabel("Time below 70 mg/dL (%)"); ax[1, col].set_title(f"({'cd'[col]}) {name}: closed loop", loc="left")
    from matplotlib.patches import Patch
    ax[0, 0].legend(handles=[Patch(facecolor="#777777", edgecolor=INK, lw=0.4, label="large error (solid)"),
                             Patch(facecolor="#777777", alpha=0.5, edgecolor=INK, lw=0.4, label="falsely safe (light)")],
                    frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "fig11_gates.png"); plt.close(fig)


if __name__ == "__main__":
    EM, EU = load(EM_SRC), load(EU_SRC)
    fig_mixing(EM, EU); fig_gates(EM, EU)
    print("extension figures ->", OUT)
