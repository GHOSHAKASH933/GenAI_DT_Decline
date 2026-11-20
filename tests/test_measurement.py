"""The instruments the paper relies on: effect probe, conformal gate, support gate, metrics."""
import numpy as np
import pytest

from genai_dt.intervention import dose_response_slope, ActionSupportGate
from genai_dt.conformal import ConformalGate
from genai_dt.control import glycaemic_metrics
from genai_dt.generality import effect_slope
from fakes import LinearDoseTwin, windows, targets


@pytest.mark.parametrize("k", [0.0, 4.0, 11.5, 30.0])
def test_effect_probes_recover_a_known_slope(k):
    X = windows(200)
    assert np.allclose(effect_slope(LinearDoseTwin(k), X), k, atol=1e-3)
    assert np.allclose(dose_response_slope(LinearDoseTwin(k), X), k, atol=1e-3)


def test_effect_probe_reports_wrong_sign():
    assert effect_slope(LinearDoseTwin(-5.0), windows(50)).mean() < 0


def test_conformal_gate_reaches_nominal_coverage_when_model_is_overconfident():
    """The twin claims 2 mg/dL of noise while the truth has 15: raw intervals are far too
    narrow, and the conformal correction must widen them to about 90 %."""
    twin = LinearDoseTwin(10.0, sd=2.0)
    Xc, Xt = windows(1500, seed=1), windows(3000, seed=2)
    Yc, Yt = targets(twin, Xc, 15.0, 3), targets(twin, Xt, 15.0, 4)
    gate = ConformalGate(alpha=0.10).fit(twin, Xc, Yc, match_action_support=False)
    cov, _ = gate.coverage(twin, Xt, Yt)
    assert 0.87 <= cov <= 0.94
    assert gate.Q > 0


def test_conformal_gate_decisions():
    gate = ConformalGate(alpha=0.1, width_tau=50.0)
    assert gate.decide(90.0, 120.0) == (1.0, False)      # narrow and safe: act
    assert gate.decide(60.0, 100.0) == (0.0, False)      # lower bound below 70: withhold
    assert gate.decide(80.0, 200.0) == (0.0, True)       # too wide: abstain


def test_support_gate_refuses_doses_never_seen_in_similar_states():
    Xtr = windows(800, seed=5, dose=np.random.default_rng(0).uniform(0, 1.0, 800))
    gate = ActionSupportGate(k=50, min_support=0.05).fit(Xtr)
    assert gate.admissible(windows(20, seed=6, dose=np.full(20, 0.5))).all()
    assert not gate.admissible(windows(20, seed=6, dose=np.full(20, 2.0))).any()


def test_glycaemic_metrics_on_a_hand_made_trace():
    g = np.array([100.0] * 10 + [60.0] * 4 + [200.0] * 6)
    m = glycaemic_metrics(dict(truth=g, correction=np.ones(20) * 0.5, abstained=np.zeros(20)))
    assert m["tir"] == pytest.approx(50.0) and m["tbr"] == pytest.approx(20.0)
    assert m["tar"] == pytest.approx(30.0) and m["hypo_events"] == 1
    assert m["total_correction"] == pytest.approx(10.0)
