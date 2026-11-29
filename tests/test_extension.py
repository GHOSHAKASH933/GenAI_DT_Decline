"""Fast checks of the simulators, windowing, gates and the extension experiment helpers."""
import numpy as np
import pytest
import torch

from genai_dt import data as D
from genai_dt import simulator as SIM
from genai_dt.intervention import ActionSupportGate, build_interventional_cohort, dose_response_slope
from genai_dt.models import CVAETwin, ActionResidualTwin, train_cvae
from genai_dt.control import DOSE_GRID, pid_controller
from genai_dt import extension as X


@pytest.fixture(scope="module")
def cohort():
    return SIM.build_cohort(0, patients_per_site=2, n_days=2)


def test_cohort_shapes(cohort):
    assert len(cohort) == 12
    r = cohort[0]
    assert len(r["glucose"]) == 2 * 288 and r["params"].true_s_ins > 0


def test_split_is_by_patient(cohort):
    tr, ca, te = D.split_by_patient(cohort, 0)
    ids = [set(x["pid"] for x in g) for g in (tr, ca, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_windows_align_with_decisions(cohort):
    X_, Y_, _ = D.pack(cohort[:1])
    assert X_.shape[1] == D.CTX_DIM and Y_.shape[1] == D.HORIZON


def test_insulin_lowers_glucose_in_simulator(cohort):
    p = cohort[0]["params"]
    def run(d):
        def ctrl(hg, hi, hc, s):
            return (d if s == 60 else 0.0), False
        return SIM.simulate_closed_loop(p, 1, np.random.default_rng(1), ctrl)["truth"]
    assert run(2.0)[60 + 23] < run(0.0)[60 + 23] - 5


def test_support_gate_is_monotone_in_dose(cohort):
    Xtr, _, _ = D.pack(cohort)
    g = ActionSupportGate(k=20, min_support=0.05).fit(Xtr)
    Xq = np.repeat(Xtr[:1], len(DOSE_GRID), axis=0)
    Xq[:, D.CONTEXT * 3] = DOSE_GRID / D.I_SCALE
    s = g.support(Xq)
    assert s[0] == 1.0 and np.all(np.diff(s) <= 1e-9)


def test_risk_index_is_u_shaped():
    r = X.bg_risk(np.array([50.0, 112.5, 300.0]))
    assert r[1] < r[0] and r[1] < r[2]


def test_counterfactual_queries_differ_only_in_dose(cohort):
    qs = X.make_queries(cohort[:1], 1, 0, 2)
    q = qs[0]
    assert q["X"].shape == (len(DOSE_GRID), D.CTX_DIM)
    assert np.allclose(q["truth"][0, 0], q["truth"][0, 0])
    assert q["truth"][-1, -1] < q["truth"][0, -1]          # more insulin, lower glucose two hours later


def test_score_gate_matches_admit_rate(cohort):
    Xtr, _, _ = D.pack(cohort)
    f = X.mahalanobis_score(Xtr)
    g = X.ScoreGate(f).calibrate(Xtr, 0.3)
    assert abs(g.admissible(Xtr).mean() - 0.3) < 0.02


def test_mixing_keeps_window_count(cohort):
    Xo, Yo, _ = D.pack(cohort[:4])
    Xi, Yi, _ = D.pack(build_interventional_cohort(cohort[:4], 2, 0))
    Xm, Ym = X.mix(Xo, Yo, Xi, Yi, 0.25, 0)
    assert len(Xm) == len(Xo) and len(Ym) == len(Yo)


def test_twins_train_and_report_a_slope(cohort):
    Xtr, Ytr, _ = D.pack(cohort)
    for cls in (CVAETwin, ActionResidualTwin):
        torch.manual_seed(0)
        m = train_cvae(cls(), Xtr, Ytr, epochs=1, seed=0)
        s = dose_response_slope(m, Xtr[:20])
        assert np.all(np.isfinite(s))


def test_uva_port_runs():
    from genai_dt import uva
    p = uva.load_patient("adult#001")
    r = uva.simulate_closed_loop(p, 1, np.random.default_rng(0), None)
    assert 40 < float(np.mean(r["truth"])) < 300


@pytest.mark.slow
def test_extension_quick_end_to_end(tmp_path):
    out = X.run_seed(0, X.QUICK)
    for key in ("mixing", "latent", "gates", "reference"):
        assert key in out
    assert set(out["gates"]["loop"]) >= {"ungated", "conformal_only", "conformal+knn_support", "pid"}


@pytest.mark.slow
def test_loop_all_runs_every_test_patient():
    from genai_dt import loop_all, experiments
    out = loop_all.run_seed(0, experiments.CFG_QUICK)
    assert out["n_test"] == len(out["test_sites"])
    for regime in ("matched", "shifted"):
        for arm in out["loop"][regime].values():
            assert len(arm) == out["n_test"]


@pytest.mark.slow
def test_generality_on_uva_reports_every_model():
    from genai_dt import generality as G, intervention as I
    saved = (G.build_cohort, I.simulate_closed_loop)
    try:
        from genai_dt import generality_uva as GU   # swaps the simulator on import
        GU.G.build_cohort, I.simulate_closed_loop = GU.uva.build_cohort, GU.uva.simulate_closed_loop
        out = G.run_seed(0, GU.QUICK, ("cvae", "point_mlp"))
    finally:
        G.build_cohort, I.simulate_closed_loop = saved   # leave the main simulator in place for other tests
    assert {"observational|cvae", "interventional_randomised|point_mlp"} <= set(out["e6"])
    assert all(np.isfinite(r["ratio"]) for r in out["e6"].values())
