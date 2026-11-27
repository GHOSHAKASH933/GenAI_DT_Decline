"""Headline results of the study as Markdown (means over seeds).
Usage: python paper2/summarise.py > results/summary.md"""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
mean = lambda v: float(np.mean(v))


def load(name):
    p = R / name
    return json.load(open(p))["runs"] if p.exists() else None


def main():
    MAIN, UVA, EM, EU = load("results.json"), load("uva_results.json"), load("extension_main.json"), load("extension_uva.json")
    print("### Share of the true insulin effect learned (1.00 is correct)\n")
    print("| Model | Training data | Main simulator | UVA/Padova |\n|---|---|---|---|")
    for k, lab in (("cvae", "CVAE twin"), ("ar_twin", "AR-Twin"), ("point_mlp", "Deterministic MLP")):
        for d, dl in (("observational", "routine care"), ("interventional_titrated", "titrated doses"),
                      ("interventional_randomised", "randomised doses")):
            a = mean([r["e1"][f"{d}|{k}"]["ratio"] for r in MAIN]); b = mean([r["e1"][f"{d}|{k}"]["ratio"] for r in UVA])
            print(f"| {lab} | {dl} | {a:.2f} | {b:.2f} |")
    print("\n### Closed loop, matched condition: time below 70 mg/dL (%)\n")
    print("| Controller | Main simulator | UVA/Padova |\n|---|---|---|")
    for a, lab in (("basal_only", "No corrections"), ("pid", "PID"), ("twin_obs_ungated", "Twin, no gate"),
                   ("twin_obs_conformal", "Twin, conformal gate"), ("twin_obs_dual", "Twin, both gates"),
                   ("twin_int_dual", "AR-Twin (randomised data), both gates")):
        v = [mean([mean([p["tbr"] for p in r["loop"]["matched"][a]]) for r in X]) for X in (MAIN, UVA)]
        print(f"| {lab} | {v[0]:.1f} | {v[1]:.1f} |")
    if EM and EU:
        print("\n### Second round: randomised share needed, dose ranking and alternative gates\n")
        print("| Randomised share | CVAE (main) | Gaussian MLP (main) | CVAE (UVA) | Gaussian MLP (UVA) |\n|---|---|---|---|---|")
        fr = sorted({float(k.split("|")[1]) for k in EM[0]["mixing"]})
        for f in fr:
            g = lambda E, k: mean([r["mixing"][f"{k}|{f}"]["ratio"] for r in E])
            print(f"| {100 * f:g}% | {g(EM, 'cvae'):.2f} | {g(EM, 'gauss_mlp'):.2f} | {g(EU, 'cvae'):.2f} | {g(EU, 'gauss_mlp'):.2f} |")
        print("\n| Gate (with conformal outcome gate) | TBR main (%) | TBR UVA (%) | AUROC falsely-safe (main) |\n|---|---|---|---|")
        for g, lab in (("knn_support", "k-NN action support"), ("mahalanobis", "Mahalanobis distance"),
                       ("knn_distance", "k-NN distance"), ("ensemble", "Ensemble disagreement"),
                       ("conformal_width", "Conformal width")):
            t = [mean([r["gates"]["loop"][f"conformal+{g}"]["tbr"] for r in E]) for E in (EM, EU)]
            au = mean([r["gates"][g]["auroc_danger"] for r in EM])
            print(f"| {lab} | {t[0]:.1f} | {t[1]:.1f} | {au:.2f} |")
        t = [mean([r["gates"]["loop"]["pid"]["tbr"] for r in E]) for E in (EM, EU)]
        print(f"| PID controller (reference) | {t[0]:.1f} | {t[1]:.1f} | - |")
        rho = [mean([r["mixing"]["cvae|0.0"]["spearman"] for r in E]) for E in (EM, EU)]
        print(f"\nDose ranking of the routine-care CVAE twin against true counterfactuals: Spearman {rho[0]:.2f} (main), {rho[1]:.2f} (UVA/Padova).")


if __name__ == "__main__":
    main()
