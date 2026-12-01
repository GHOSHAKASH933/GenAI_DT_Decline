"""HUPA-UCM loader: grid, interpolated-value detection, channel sums and exclusion rule (synthetic files)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from realdata import hupa


def write(tmp, name, n_days=2, bolus_every=96, meal_every=96, gap=None):
    t = pd.date_range("2020-01-01 00:05", periods=n_days * 288, freq="5min")
    q = t[t.minute % 15 == 0]
    g15 = 100 + 40 * np.sin(np.arange(len(q)) / 10.0)
    g15 = np.round(g15)                                     # sensor readings are integers
    s = pd.Series(g15, index=q).reindex(t).interpolate(limit_direction="both")
    if gap is not None:                                     # the providers filled gaps by interpolation
        a, b = gap
        s.iloc[a:b] = np.nan
        s = s.interpolate()
        s.iloc[a:b] = s.iloc[a:b] + 0.37                    # make the filled values fractional
    d = pd.DataFrame(dict(time=t.strftime("%Y-%m-%dT%H:%M:%S"), glucose=s.to_numpy(), calories=0.0, heart_rate=70.0,
                          steps=0.0, basal_rate=0.05, bolus_volume_delivered=0.0, carb_input=0.0))
    d.loc[2::bolus_every, "bolus_volume_delivered"] = 2.0   # 00:15
    d.loc[3::bolus_every, "bolus_volume_delivered"] = 1.0   # 00:20, same 15-minute step: summed
    d.loc[2::meal_every, "carb_input"] = 4.0
    (tmp / "HUPA_UCM").mkdir(exist_ok=True)
    d.to_csv(tmp / "HUPA_UCM" / name, sep=";", index=False)


def test_grid_channels_and_gap_detection(tmp_path):
    write(tmp_path, "HUPA0001P.csv", gap=(100, 160))
    r = hupa.load_file(tmp_path / "HUPA_UCM" / "HUPA0001P.csv")
    assert len(r["glucose"]) == 2 * 96
    assert r["insulin"].max() == pytest.approx(3.0)        # 2 + 1 IU in one 15-minute step
    assert set(np.unique(r["carbs"])) <= {0.0, 1.0}
    assert (r["insulin"] > 0).sum() == 6 and (r["carbs"] > 0).sum() == 6
    # the filled stretch (5-min rows 100-160, i.e. about 20 quarter hours) is a gap longer than 30 min
    assert np.isnan(r["glucose"]).sum() >= 15
    assert r["real_share"] < 1.0


def test_exclusion_needs_one_bolus_and_one_meal_per_day(tmp_path):
    write(tmp_path, "HUPA0001P.csv")                        # 3 boluses and meals a day: kept
    write(tmp_path, "HUPA0002P.csv", bolus_every=10 ** 6)   # one bolus in two days: dropped
    write(tmp_path, "HUPA0003P.csv", meal_every=10 ** 6)    # one meal in two days: dropped
    recs = hupa.load_all(str(tmp_path))
    assert [r["pid"] for r in recs] == ["HUPA0001"]
    assert recs[0]["dtype"] == "T1DM"


def test_max_days_cap(tmp_path):
    write(tmp_path, "HUPA0001P.csv", n_days=20)
    r = hupa.load_file(tmp_path / "HUPA_UCM" / "HUPA0001P.csv", max_days=14)
    assert len(r["glucose"]) <= 14 * 96


