"""
Closed loop on every test patient (robustness check for E4).

The main experiment (experiments.py) runs the closed loop on the first ten test patients of each
seed, who come from four of the six sites. This script rebuilds the same cohort, split and twins
for each seed and runs the same six controller arms on all test patients, so the result can be
checked on every site. The first ten patients reproduce the main experiment's closed-loop runs.

    python -m genai_dt.loop_all --start 0 --seeds 2 --out results/loop_all_0.json
"""
from __future__ import annotations

import argparse, json, os, time
import numpy as np
import torch

from . import data as D
from .simulator import build_cohort
from .models import CVAETwin, ActionResidualTwin, train_cvae
from .intervention import build_interventional_cohort
from .experiments import e3_e4, CFG_FULL, CFG_QUICK, OUT


def run_seed(seed, cfg):
    t0 = time.time()
    cohort = build_cohort(seed, patients_per_site=cfg["patients_per_site"], n_days=cfg["n_days"])
    train, calib, test = D.split_by_patient(cohort, seed)
    Xo, Yo, _ = D.pack(train)
    int_rand = build_interventional_cohort(train, cfg["n_days"], seed, state_independent=True)
    Xi, Yi, _ = D.pack(int_rand)

    torch.manual_seed(seed)
    obs_twin = train_cvae(CVAETwin(), Xo, Yo, epochs=cfg["epochs"], seed=seed)
    torch.manual_seed(seed)
    int_twin = train_cvae(ActionResidualTwin(), Xi, Yi, epochs=cfg["epochs"], seed=seed)

    cfg_all = dict(cfg, loop_patients=len(test))
    _, loop = e3_e4(obs_twin, int_twin, Xo, Xi, calib, test, seed, cfg_all)
    print(f"  seed {seed}: {len(test)} test patients from "
          f"{len({r['site'] for r in test})} sites, done in {time.time() - t0:.0f}s", flush=True)
    return dict(seed=seed, n_test=len(test), main_loop_patients=cfg["loop_patients"],
                test_sites=[r["site"] for r in test], loop=loop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUT, "loop_all.json"))
    a = ap.parse_args()
    cfg = CFG_QUICK if a.quick else CFG_FULL
    print(f"config: {cfg}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(s, cfg))
        with open(a.out, "w") as f:
            json.dump(dict(config=cfg, runs=runs), f, indent=2)
    print(f"wrote {a.out} ({len(runs)} seeds)")


if __name__ == "__main__":
    main()
