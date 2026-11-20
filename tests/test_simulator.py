"""Virtual patients: reproducible given a seed, physiological, and with a positive insulin effect."""
import numpy as np
import pytest

from genai_dt.simulator import build_cohort, measure_sensitivity, sample_patient, SITE_ARCHETYPES


@pytest.fixture(scope="module")
def cohort():
    return build_cohort(0, patients_per_site=1, n_days=1)


def test_cohort_layout(cohort):
    assert len(cohort) == len(SITE_ARCHETYPES)
    for r in cohort:
        assert len(r["glucose"]) == len(r["insulin"]) == len(r["carbs"])
        assert np.isfinite(r["glucose"]).all()
        assert 30 < r["glucose"].min() and r["glucose"].max() < 450
        assert r["params"].true_s_ins > 0


def test_cohort_is_reproducible(cohort):
    again = build_cohort(0, patients_per_site=1, n_days=1)
    assert all(np.array_equal(a["glucose"], b["glucose"]) for a, b in zip(cohort, again))


def test_insulin_sensitive_site_responds_more_to_insulin():
    rng = np.random.default_rng(0)
    sens = [measure_sensitivity(sample_patient(rng, "A_insulin_sensitive"))[0] for _ in range(4)]
    res = [measure_sensitivity(sample_patient(rng, "B_insulin_resistant"))[0] for _ in range(4)]
    assert np.mean(sens) > np.mean(res)
