"""R5 measurement: the learned-effect probe on the 15-minute layout returns a known effect.

Importing the real-data code reconfigures genai_dt.data for 15-minute records for the
whole process, so the check runs in a separate interpreter and leaves the other tests'
5-minute configuration alone."""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE = """
import sys
sys.path[:0] = [{root!r}, {realdata!r}, {tests!r}]
import numpy as np
import real_generality as RG
import fakes
assert RG.D.CONTEXT == 8 and RG.D.HORIZON == 8
X = fakes.windows(300, seed=1)
for k, sd in ((12.0, 0.0), (-3.0, 0.0), (25.0, 20.0)):
    s = RG.slope_crn(fakes.LinearDoseTwin(k=k, sd=sd), X, n_samples=16)
    assert np.allclose(s, k, atol=1e-3), (k, s.mean())
print("ok")
"""


def test_effect_probe_recovers_known_effect_on_15_minute_layout():
    code = CODE.format(root=str(ROOT), realdata=str(ROOT / "realdata"), tests=str(ROOT / "tests"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")
