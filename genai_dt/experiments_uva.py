"""
Replication of the main study on the UVA/Padova simulator (30 virtual patients
of simglucose v0.2.11). Same experiments, models and statistics as
genai_dt.experiments; only the patient simulator is swapped.

Sites are the three simglucose populations (adolescents, adults, children),
which gives a strongly non-IID federation.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path

from . import experiments as E
from . import intervention as I
from . import uva

ROOT = Path(__file__).resolve().parents[1]

# swap the simulator everywhere the driver and the exploration code look it up
E.build_cohort = uva.build_cohort
E.simulate_closed_loop = uva.simulate_closed_loop
I.simulate_closed_loop = uva.simulate_closed_loop

CFG = dict(E.CFG_FULL, patients_per_site=10, n_days=10, loop_patients=6)
QUICK = dict(E.CFG_QUICK, patients_per_site=5, n_days=3, loop_patients=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=0, help="first seed; lets a run be split across processes")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "uva_results.json"))
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    print("UVA/Padova replication; config", cfg, flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(E.run_seed(s, cfg))
        json.dump(dict(config=cfg, simulator="UVA/Padova (simglucose v0.2.11)", runs=runs),
                  open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
