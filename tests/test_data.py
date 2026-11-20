"""Windowing, normalisation and patient-level splits."""
import numpy as np

import genai_dt.data as D


def record(pid, site, n=600, seed=0):
    rng = np.random.default_rng(seed)
    return dict(glucose=rng.uniform(80, 220, n).astype(np.float32),
                insulin=(rng.uniform(size=n) < 0.05).astype(np.float32),
                carbs=(rng.uniform(size=n) < 0.02).astype(np.float32) * 40,
                pid=pid, site=site)


def test_windows_shapes_and_round_trip():
    r = record("a", "s")
    X, Y = D.windows_from_record(r)
    assert X.shape[1] == D.CTX_DIM and Y.shape[1] == D.HORIZON and len(X) == len(Y) > 0
    assert np.allclose(X[0, :D.CONTEXT] * D.G_SCALE + D.G_MEAN, r["glucose"][:D.CONTEXT], atol=1e-3)
    assert np.allclose(D.denorm(Y[0]), r["glucose"][D.CONTEXT:D.CONTEXT + D.HORIZON], atol=1e-3)


def test_windows_start_on_decision_epochs():
    r = record("a", "s")
    X, _ = D.windows_from_record(r)
    n = len(r["glucose"])
    assert len(X) == len(np.arange(0, n - D.CONTEXT - D.HORIZON, D.DECISION_PERIOD))


def test_split_is_by_patient_and_complete():
    cohort = [record(f"{s}:{k}", s, seed=k) for s in ("A", "B", "C") for k in range(10)]
    for seed in range(3):
        tr, ca, te = D.split_by_patient(cohort, seed)
        ids = [{r["pid"] for r in grp} for grp in (tr, ca, te)]
        assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
        assert set().union(*ids) == {r["pid"] for r in cohort}
        assert all(len([r for r in te if r["site"] == s]) == 2 for s in ("A", "B", "C"))


def test_pack_tracks_patient_of_each_window():
    recs = [record("p1", "A", seed=1), record("p2", "A", seed=2)]
    X, Y, P = D.pack(recs)
    assert len(X) == len(Y) == len(P) and set(P) == {"p1", "p2"}
