"""
R6 report: the doubly robust (DML) estimate of the insulin effect against the twins of E6.

Reads results/dr_main.json, dr_uva.json and real_dr.json (written by genai_dt.dr_baseline and
realdata/real_dr.py) and, for comparison, results/generality.json and generality_uva.json. Prints
the summary and writes the LaTeX table rows to results/dr_tex.txt.

    python analysis/dr_report.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.analyse import boot_ci

RES = ROOT / "results"
DATA = (("observational", "Routine care"), ("interventional_titrated", "Titrated doses"),
        ("interventional_randomised", "Randomised doses"))
FREE = ("point_mlp", "gauss_mlp", "transformer", "diffusion")      # families without an inferred latent


def ci(v, p=2):
    v = np.asarray(v, float); lo, hi = boot_ci(v)
    sep = " to " if lo < 0 or hi < 0 else "--"
    f = lambda x: f"{x:.{p}f}".replace("-", "$-$")
    return f"{f(v.mean())} ({f(lo)}{sep}{f(hi)})"


def m(v, p=2):
    return f"{np.mean(v):.{p}f}".replace("-", "$-$")


def sim_rows(sim, gfile, label):
    d = json.load(open(RES / f"dr_{sim}.json"))["runs"]
    g = json.load(open(RES / gfile))["runs"]
    assert [r["seed"] for r in d] == [r["seed"] for r in g], "DML and E6 runs must share seeds"
    assert max(abs(a["true_sensitivity"] - b["true_sensitivity"]) for a, b in zip(d, g)) < 1e-9, \
        "DML and E6 must use the same cohorts"
    rows, summary = [], {}
    for j, (ds, name) in enumerate(DATA):
        r = {ln: [x["dml"][f"{ds}|{ln}"] for x in d] for ln in ("ridge", "boosting")}
        free = [float(np.mean([x["e6"][f"{ds}|{k}"]["ratio"] for x in g])) for k in FREE]
        cv = [x["e6"][f"{ds}|cvae"]["ratio"] for x in g]
        summary[ds] = dict(
            ridge=float(np.mean([q["ratio"] for q in r["ridge"]])),
            boosting=float(np.mean([q["ratio"] for q in r["boosting"]])),
            covers={ln: int(sum(q["ratio_lo"] <= 1 <= q["ratio_hi"] for q in r[ln])) for ln in r},
            se_rel={ln: float(np.mean([q["se"] for q in r[ln]]) / np.mean([x["true_sensitivity"] for x in d])) for ln in r},
            resid={ln: float(np.mean([q["resid_share"] for q in r[ln]])) for ln in r},
            dosed=float(np.mean([q["dosed"] for q in r["ridge"]])),
            cvae=float(np.mean(cv)), free=(min(free), max(free)))
        rows.append(f"{label if j == 0 else ''} & {name} & {ci([q['ratio'] for q in r['ridge']])} & "
                    f"{ci([q['ratio'] for q in r['boosting']])} & {m(cv)} & "
                    f"{m([min(free)])}--{m([max(free)])} \\\\")
    return rows, summary


def real_summary():
    r = json.load(open(RES / "real_dr.json"))["runs"]
    out = {}
    for s in ("all", "no_meal", "meal"):
        out[s] = {ln: dict(effect=ci([x["dml"][f"{s}|{ln}"]["effect"] for x in r]),
                           positive=int(sum(x["dml"][f"{s}|{ln}"]["effect"] > 0 for x in r)),
                           excl_zero_neg=int(sum(x["dml"][f"{s}|{ln}"]["hi"] < 0 for x in r)),
                           resid=float(np.mean([x["dml"][f"{s}|{ln}"]["resid_share"] for x in r])),
                           dosed=float(np.mean([x["dml"][f"{s}|{ln}"]["dosed"] for x in r])),
                           n=float(np.mean([x["dml"][f"{s}|{ln}"]["n"] for x in r])))
                  for ln in ("ridge", "boosting")}
        out[s]["raw"] = ci([x["raw"][s] for x in r])
    return out


def main():
    rows_m, sm = sim_rows("main", "generality.json", "Main")
    rows_u, su = sim_rows("uva", "generality_uva.json", "UVA/Padova")
    rs = real_summary()
    with open(RES / "dr_tex.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rows_m) + "\n\\midrule\n" + "\n".join(rows_u) + "\n")
    print(json.dumps(dict(main=sm, uva=su, real=rs), indent=1))
    print("wrote", RES / "dr_tex.txt")


if __name__ == "__main__":
    main()
