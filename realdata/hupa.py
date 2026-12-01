"""
Loader for the HUPA-UCM diabetes dataset (Hidalgo et al., Data in Brief 55:110559, 2024,
doi:10.1016/j.dib.2024.110559; data: Mendeley Data doi:10.17632/3hbcscwz44.1, CC BY 4.0).

25 adults with type 1 diabetes, FreeStyle Libre 2 CGM, insulin pump or multiple daily
injections, free-living. We use the preprocessed per-patient files (HUPA00xxP.csv, 5-minute
grid) and build the same three channels as realdata/shanghai.py, on a 15-minute grid:

  glucose  CGM in mg/dL. The Libre records every 15 minutes; the providers interpolated the
           series linearly to 5 minutes and also filled gaps that way. We keep only the values
           on the clock's quarter hours (the sensor's own grid) and treat a value as a reading
           only if it is a whole number: Libre readings are integers, so a fractional value on
           the 15-minute grid was filled in. Gaps of up to 30 minutes are then interpolated,
           as for the Shanghai records.
  insulin  IU of bolus insulin delivered in the 15-minute step. Basal insulin is not part of the
           action channel (as for Shanghai, where long-acting insulin and the pump basal rate are
           left out).
  meal     1 if carbohydrates were recorded in the step, else 0. The source mixes units (servings
           of 10 g for most patients, apparently grams for a few), so meals enter as events, as
           for Shanghai.

Patients with fewer recorded boluses or meals than days are excluded, because their action
channels would be mostly empty. Each patient contributes at most the first `MAX_DAYS` days, the length of the
other records, so that the three long records (89 to 573 days) do not dominate.
"""
from __future__ import annotations
import glob, os
import numpy as np
import pandas as pd

STEP_MIN = 15
MAX_DAYS = 14


def load_file(path, max_days=MAX_DAYS):
    d = pd.read_csv(path, sep=";", parse_dates=["time"])
    t0 = d["time"].iloc[0].ceil(f"{STEP_MIN}min")             # first full quarter hour
    d = d[(d["time"] >= t0) & (d["time"] < t0 + pd.Timedelta(days=max_days))]
    # 15-minute grid on the quarter hours; insulin and carbs summed over the three 5-min steps
    # ending at each grid point's next quarter hour (the step [t, t + 15 min))
    q = d["time"].dt.floor(f"{STEP_MIN}min")
    agg = d.groupby(q).agg(bolus=("bolus_volume_delivered", "sum"), carbs=("carb_input", "sum"))
    on = d[d["time"].dt.minute % STEP_MIN == 0].set_index("time")["glucose"]
    idx = pd.date_range(agg.index.min(), agg.index.max(), freq=f"{STEP_MIN}min")
    g = on.reindex(idx).to_numpy(dtype=float)
    real = np.isfinite(g) & (np.abs(g - np.round(g)) < 1e-6)
    g = np.where(real, g, np.nan)
    gs = pd.Series(g).interpolate(limit=2, limit_area="inside").to_numpy()
    ins = agg["bolus"].reindex(idx).fillna(0).to_numpy()
    meal = (agg["carbs"].reindex(idx).fillna(0).to_numpy() > 0).astype(float)
    base = os.path.basename(path)
    return dict(glucose=gs.astype(np.float32), insulin=ins.astype(np.float32), carbs=meal.astype(np.float32),
                pid=base[:8], file=base, dtype="T1DM", real_share=float(real.mean()))


def load_all(root, max_days=MAX_DAYS):
    recs = []
    for f in sorted(glob.glob(os.path.join(root, "HUPA_UCM", "HUPA*P.csv"))):
        r = load_file(f, max_days)
        days = len(r["glucose"]) * STEP_MIN / 1440
        if (r["insulin"] > 0).sum() >= days and (r["carbs"] > 0).sum() >= days:
            recs.append(r)
    return recs


def describe(root, max_days=MAX_DAYS):
    """Aggregate description of the cohort as used (no per-patient values)."""
    files = sorted(glob.glob(os.path.join(root, "HUPA_UCM", "HUPA*P.csv")))
    recs = load_all(root, max_days)
    g = np.concatenate([r["glucose"] for r in recs]); gf = g[np.isfinite(g)]
    ins = np.concatenate([r["insulin"] for r in recs]); meal = np.concatenate([r["carbs"] for r in recs])
    days = [len(r["glucose"]) * STEP_MIN / 1440 for r in recs]
    return dict(n_files=len(files), n_patients=len(recs), max_days=max_days, days_total=float(sum(days)),
                days_min=float(min(days)), days_max=float(max(days)), cgm_mean=float(gf.mean()), cgm_sd=float(gf.std()),
                tir=float(((gf >= 70) & (gf <= 180)).mean()), tbr=float((gf < 70).mean()),
                real_cgm_share=float(np.mean([r["real_share"] for r in recs])), usable_share=float(np.isfinite(g).mean()),
                bolus_step_share=float((ins > 0).mean()), median_bolus=float(np.median(ins[ins > 0])),
                meal_step_share=float((meal > 0).mean()), bolus_with_meal=float(((ins > 0) & (meal > 0)).sum() / (ins > 0).sum()))


if __name__ == "__main__":
    import sys, json
    if "--json" in sys.argv:
        root = sys.argv[sys.argv.index("--json") - 1] if sys.argv.index("--json") > 1 else "data"
        print(json.dumps(describe(root), indent=1)); raise SystemExit
    recs = load_all(sys.argv[1] if len(sys.argv) > 1 else "data")
    print("patients", len(recs))
    for r in recs:
        g = r["glucose"]
        print(f"  {r['pid']} steps {len(g):5d} real CGM {100 * r['real_share']:5.1f}%  usable {100 * np.isfinite(g).mean():5.1f}%  "
              f"bolus steps {(r['insulin'] > 0).sum():4d} median {np.median(r['insulin'][r['insulin'] > 0]):4.1f} IU  meals {(r['carbs'] > 0).sum():4d}")
    g = np.concatenate([r["glucose"] for r in recs]); g = g[np.isfinite(g)]
    print(f"CGM mean {g.mean():.1f} sd {g.std():.1f}; TIR {((g >= 70) & (g <= 180)).mean() * 100:.1f}%  TBR {(g < 70).mean() * 100:.2f}%")
    ins = np.concatenate([r["insulin"] for r in recs]); meal = np.concatenate([r["carbs"] for r in recs])
    print(f"steps with bolus {(ins > 0).mean() * 100:.2f}%  median {np.median(ins[ins > 0]):.1f} IU; meal steps {(meal > 0).mean() * 100:.2f}%; "
          f"bolus steps with a meal in the same step {((ins > 0) & (meal > 0)).sum() / (ins > 0).sum() * 100:.1f}%")
