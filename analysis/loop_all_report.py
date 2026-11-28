"""Summarise the all-patients closed loop (genai_dt/loop_all.py) and check it against the main experiment.

    python analysis/loop_all_report.py results/loop_all.json results/results.json
"""
import json, sys
import numpy as np
from scipy.stats import wilcoxon

ARMS = ["basal_only", "pid", "twin_obs_ungated", "twin_obs_conformal", "twin_obs_dual", "twin_int_dual"]


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    b = rng.choice(v, (n, len(v))).mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def per_seed(runs, regime, arm, key, pick=lambda per: per):
    return np.array([np.mean([p[key] for p in pick(r["loop"][regime][arm])]) for r in runs])


def report(all_path, main_path):
    A = json.load(open(all_path))["runs"]
    M = {r["seed"]: r for r in json.load(open(main_path))["runs"]}
    out = {"seeds": [r["seed"] for r in A]}
    # 1. the first ten patients must reproduce the main experiment
    diffs = []
    for r in A:
        for regime in ("matched", "shifted"):
            for arm in ARMS:
                new = r["loop"][regime][arm][:r["main_loop_patients"]]
                old = M[r["seed"]]["loop"][regime][arm]
                assert [p["pid_"] for p in new] == [p["pid_"] for p in old], "patient order differs"
                diffs += [abs(a["tbr"] - b["tbr"]) for a, b in zip(new, old)]
    out["max_abs_tbr_diff_first10"] = float(max(diffs))
    # 2. all patients, and the eight patients the main experiment left out
    first, rest = (lambda per: per[:10]), (lambda per: per[10:])
    for regime in ("matched", "shifted"):
        out[regime] = {}
        for arm in ARMS:
            out[regime][arm] = {k: {"all": boot(per_seed(A, regime, arm, k)),
                                    "first10": boot(per_seed(A, regime, arm, k, first)),
                                    "left_out": boot(per_seed(A, regime, arm, k, rest))}
                                for k in ("tbr", "tir", "total_correction")}
        dual, ung = per_seed(A, regime, "twin_obs_dual", "tbr"), per_seed(A, regime, "twin_obs_ungated", "tbr")
        pid = per_seed(A, regime, "pid", "tbr")
        out[regime]["p_dual_vs_ungated"] = float(wilcoxon(dual, ung).pvalue)
        out[regime]["dual_below_ungated_seeds"] = int(np.sum(dual < ung))
        out[regime]["p_dual_vs_pid"] = float(wilcoxon(dual, pid).pvalue)
    sites = sorted({s for r in A for s in r["test_sites"]})
    out["sites"] = sites
    out["left_out_sites"] = sorted({p["pid_"].split(":")[0] for r in A
                                    for p in r["loop"]["matched"]["pid"][10:]})
    out["first10_sites"] = sorted({p["pid_"].split(":")[0] for r in A
                                   for p in r["loop"]["matched"]["pid"][:10]})
    return out


if __name__ == "__main__":
    res = report(*sys.argv[1:3])
    print(json.dumps(res, indent=1))
