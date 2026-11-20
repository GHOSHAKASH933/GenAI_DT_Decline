"""Merge result files written by parallel processes (same config, disjoint seeds).

    python analysis/merge_runs.py OUT.json IN1.json IN2.json ...
"""
import json, sys

out, ins = sys.argv[1], sys.argv[2:]
parts = [json.load(open(p)) for p in ins]
runs = sorted((r for p in parts for r in p["runs"]), key=lambda r: r["seed"])
seeds = [r["seed"] for r in runs]
if len(set(seeds)) != len(seeds):
    raise SystemExit(f"duplicate seeds in inputs: {seeds}")
merged = {k: v for k, v in parts[0].items() if k != "runs"}
merged["runs"] = runs
json.dump(merged, open(out, "w"), indent=1)
print(f"wrote {out}: seeds {seeds}")
