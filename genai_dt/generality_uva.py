"""
E6 on the UVA/Padova simulator: the six-family effect-recovery comparison of
genai_dt.generality, repeated on the 30 virtual patients of simglucose v0.2.11.
Same models, recipes, probe windows and measurements; only the patient simulator
is swapped, as in genai_dt.experiments_uva.

    python -m genai_dt.generality_uva --start 0 --seeds 2 --out results/generality_uva_0.json
"""
from __future__ import annotations

import argparse, json, os
from pathlib import Path

from . import generality as G
from . import intervention as I
from . import uva

ROOT = Path(__file__).resolve().parents[1]

# swap the simulator everywhere the E6 driver and the exploration code look it up
G.build_cohort = uva.build_cohort
I.simulate_closed_loop = uva.simulate_closed_loop

CFG = dict(G.CFG_FULL, patients_per_site=10, n_days=10)
QUICK = dict(G.CFG_QUICK, patients_per_site=5, n_days=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default=",".join(G.MODELS))
    ap.add_argument("--out", default=str(ROOT / "results" / "generality_uva.json"))
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    models = tuple(a.models.split(","))
    print(f"E6 on UVA/Padova; config {cfg}  models: {models}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(G.run_seed(s, cfg, models))
        with open(a.out, "w") as f:
            json.dump(dict(config=cfg, simulator="UVA/Padova (simglucose v0.2.11)", models=list(models),
                           runs=runs), f, indent=1)
    print(f"wrote {a.out} ({len(runs)} seeds)")


if __name__ == "__main__":
    main()
