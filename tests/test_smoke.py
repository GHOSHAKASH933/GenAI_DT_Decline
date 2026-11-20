"""End-to-end run of the generality experiment on a tiny simulated cohort."""
import numpy as np
import pytest

import genai_dt.generality as G


@pytest.mark.slow
def test_generality_quick_run_produces_every_cell():
    cfg = dict(G.CFG_QUICK, patients_per_site=5, n_days=2, epochs=2, diff_epochs=2, probe_n=50)
    res = G.run_seed(0, cfg)
    assert res["true_sensitivity"] > 0
    for d in ("observational", "interventional_randomised", "interventional_titrated"):
        for m in G.MODELS:
            row = res["e6"][f"{d}|{m}"]
            assert np.isfinite(row["ratio"]) and row["rmse"] > 0
            if m != "point_mlp":
                assert 0.0 <= row["conformal_coverage"] <= 1.0
