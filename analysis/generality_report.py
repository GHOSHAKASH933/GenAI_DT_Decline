"""E6 report: table (Markdown) and figure from results/generality.json.

    python analysis/generality_report.py                 # writes results/generality.md and the figure
    python analysis/generality_report.py path/to/file.json
"""
from pathlib import Path
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from analyse import boot_ci

src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "generality.json"
R = json.load(open(src))
runs = R["runs"]
MODELS = [("cvae", "CVAE twin"), ("ar_twin", "Action-residual twin"), ("point_mlp", "Deterministic MLP"),
          ("gauss_mlp", "Gaussian MLP"), ("transformer", "Transformer, Gaussian head"), ("diffusion", "Diffusion twin")]
MODELS = [(k, n) for k, n in MODELS if k in R.get("models", [k])]
DATA = [("observational", "Observational"), ("interventional_randomised", "Randomised doses"),
        ("interventional_titrated", "Titrated doses")]


def vals(d, m, key):
    return [r["e6"][f"{d}|{m}"].get(key, np.nan) for r in runs]


def cell(v, p=2):
    v = np.asarray(v, float)
    if not np.isfinite(v).any():
        return "–"
    lo, hi = boot_ci(v)
    return f"{np.nanmean(v):.{p}f} ({lo:.{p}f} to {hi:.{p}f})" if np.isfinite(lo) else f"{np.nanmean(v):.{p}f}"


lines = [f"# E6: does the effect-recovery failure generalise beyond the CVAE?\n",
         f"Mean over {len(runs)} seeds with bootstrap 95% intervals. True insulin effect of the test patients: "
         f"{np.mean([r['true_sensitivity'] for r in runs]):.1f} mg/dL per unit. "
         "Ratio = learned effect / true effect (1 is correct, 0 is no effect, below 0 is the wrong sign). "
         "Coverage = split-conformal coverage of the two-hour glucose minimum, target 0.90, "
         "calibrated and tested on routine-care windows.\n"]
for d, dl in DATA:
    lines += [f"\n## Trained on {dl.lower()}\n",
              "| Model | Share of true effect | Wrong-sign windows | RMSE (mg/dL) | Conformal coverage |",
              "|---|---|---|---|---|"]
    for m, ml in MODELS:
        lines.append(f"| {ml} | {cell(vals(d, m, 'ratio'))} | {cell(vals(d, m, 'share_wrong_sign'))} | "
                     f"{cell(vals(d, m, 'rmse'), 1)} | {cell(vals(d, m, 'conformal_coverage'), 3)} |")
text = "\n".join(lines) + "\n"
out_md = src.with_suffix(".md")
out_md.write_text(text, encoding="utf-8")
print(text)

# ---- figure: share of the true effect, by model and training data
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
INK = "#1b1b1b"
COL = {"observational": "#b3242b", "interventional_randomised": "#1f6f8b", "interventional_titrated": "#c9a227"}
fig, ax = plt.subplots(figsize=(7.1, 2.7))
x = np.arange(len(MODELS))
w = 0.26
for j, (d, dl) in enumerate(DATA):
    m = np.array([np.nanmean(vals(d, k, "ratio")) for k, _ in MODELS])
    ci = np.array([boot_ci(vals(d, k, "ratio")) for k, _ in MODELS])
    err = np.clip(np.stack([m - ci[:, 0], ci[:, 1] - m]), 0, None)
    err = np.nan_to_num(err)
    ax.bar(x + (j - 1) * w, m, w, color=COL[d], edgecolor=INK, lw=0.4, label=dl, yerr=err,
           error_kw=dict(ecolor=INK, elinewidth=0.6, capsize=1.5))
ax.axhline(1.0, color=INK, lw=0.8, ls=(0, (4, 2)))
ax.axhline(0.0, color=INK, lw=0.6)
ax.text(-0.45, 1.02, "true effect", ha="left", va="bottom", fontsize=6.5)
ax.set_xticks(x)
ax.set_xticklabels([n.replace(", ", ",\n").replace(" twin", "\ntwin") for _, n in MODELS], fontsize=7)
ax.set_ylabel("Learned / true insulin effect")
ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
ax.set_title("Insulin effect recovered by six model families under three data regimes", loc="left", fontsize=8.5)
fig_dir = ROOT / "results" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
stem = "fig7_generality" if src.name == "generality.json" else f"fig7_{src.stem}"
fig.savefig(fig_dir / f"{stem}.png")
fig.savefig(fig_dir / f"{stem}.pdf")
print(f"wrote {out_md} and {fig_dir / stem}.png/.pdf")
