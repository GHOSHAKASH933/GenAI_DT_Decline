"""Small stand-in models with known behaviour, used to test the measurement code."""
import numpy as np
import torch

import genai_dt.data as D

ACT = D.CONTEXT * 3


class LinearDoseTwin:
    """Future glucose = current glucose - k * (first planned dose) at every step, plus
    optional Gaussian noise of `sd` mg/dL. k is the true effect in mg/dL per unit."""

    def __init__(self, k=12.0, sd=0.0):
        self.k, self.sd = k, sd

    @torch.no_grad()
    def sample(self, x, n_samples=32, include_obs_noise=True):
        g_now = x[:, D.CONTEXT - 1] * D.G_SCALE + D.G_MEAN
        dose = x[:, ACT] * D.I_SCALE
        m = ((g_now - self.k * dose - D.G_MEAN) / D.G_SCALE)[:, None].expand(-1, D.HORIZON)
        s = m.unsqueeze(0).expand(n_samples, *m.shape).clone()
        if include_obs_noise and self.sd > 0:
            s = s + torch.randn_like(s) * self.sd / D.G_SCALE
        return s


def windows(n=400, seed=0, dose=None):
    """Random context windows in the twin's encoding: flat history at 100-250 mg/dL."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(100, 250, n)
    X = np.zeros((n, D.CTX_DIM), np.float32)
    X[:, :D.CONTEXT] = ((g - D.G_MEAN) / D.G_SCALE)[:, None]
    if dose is not None:
        X[:, ACT] = np.asarray(dose, np.float32) / D.I_SCALE
    return X


def targets(model, X, sd, seed):
    """Observed futures: the model's own mean plus Gaussian noise of `sd` mg/dL."""
    rng = np.random.default_rng(seed)
    m = model.sample(torch.as_tensor(X), n_samples=1, include_obs_noise=False)[0].numpy()
    return (m + rng.normal(0, sd / D.G_SCALE, m.shape)).astype(np.float32)
