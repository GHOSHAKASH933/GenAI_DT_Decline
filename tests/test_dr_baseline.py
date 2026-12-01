"""R6: the DML estimator recovers a known dose effect under measured confounding, where a naive
regression of outcome on dose does not, and reports the loss of overlap when the dose is a
deterministic function of the context."""
import numpy as np

from genai_dt import data as D
from genai_dt import dr_baseline as DR


def confounded(n=4000, effect=10.0, noise_dose=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D.CTX_DIM)).astype(np.float32) * 0.3
    g_now = X[:, D.CONTEXT - 1] * D.G_SCALE + D.G_MEAN          # current glucose drives the dose
    dose = np.clip(0.02 * (g_now - 120) + noise_dose * rng.normal(size=n), 0, None)
    X[:, D.CONTEXT * 3] = dose / D.I_SCALE
    # outcome: high glucose stays high (confounding path) and each unit lowers it by `effect`
    end = g_now + 0.5 * (g_now - 140) - effect * dose + 5 * rng.normal(size=n)
    Y = np.repeat(((end - D.G_MEAN) / D.G_SCALE)[:, None], D.HORIZON, axis=1).astype(np.float32)
    groups = np.arange(n) // 40                                 # 100 "patients"
    return X, Y, groups, dose, end


def test_dml_recovers_effect_where_naive_regression_does_not():
    X, Y, groups, dose, end = confounded()
    naive = -np.polyfit(dose, end, 1)[0]
    assert naive < 0                                            # confounding flips the naive sign
    for name, make in DR.learners(0).items():
        r = DR.dml(X, Y, groups, make, folds=5)
        assert abs(r["effect"] - 10.0) < 1.5, (name, r)
        assert r["lo"] < 10.0 < r["hi"], (name, r)
        assert 0.3 < r["resid_share"] <= 1.0


def test_overlap_diagnostic_falls_when_dose_is_nearly_deterministic():
    X, Y, groups, _, _ = confounded(noise_dose=0.02)
    r = DR.dml(X, Y, groups, DR.learners(0)["ridge"], folds=5)
    assert r["resid_share"] < 0.2
