# E6: does the effect-recovery failure generalise beyond the CVAE?

Mean over 8 seeds with bootstrap 95% intervals. True insulin effect of the test patients: 22.5 mg/dL per unit. Ratio = learned effect / true effect (1 is correct, 0 is no effect, below 0 is the wrong sign). Coverage = split-conformal coverage of the two-hour glucose minimum, target 0.90, calibrated and tested on routine-care windows.


## Trained on observational

| Model | Share of true effect | Wrong-sign windows | RMSE (mg/dL) | Conformal coverage |
|---|---|---|---|---|
| CVAE twin | -0.05 (-0.08 to -0.02) | 0.84 (0.71 to 0.95) | 29.8 (28.1 to 31.6) | 0.899 (0.887 to 0.912) |
| Action-residual twin | 0.04 (0.03 to 0.05) | 0.00 (0.00 to 0.00) | 28.6 (26.6 to 30.7) | 0.906 (0.892 to 0.918) |
| Deterministic MLP | 0.31 (0.15 to 0.44) | 0.18 (0.05 to 0.37) | 19.1 (18.4 to 19.7) | – |
| Gaussian MLP | 0.08 (-0.02 to 0.19) | 0.39 (0.20 to 0.56) | 18.8 (18.0 to 19.5) | 0.927 (0.904 to 0.945) |
| Transformer, Gaussian head | 0.07 (-0.07 to 0.21) | 0.34 (0.10 to 0.60) | 19.0 (18.3 to 19.8) | 0.919 (0.899 to 0.938) |
| Diffusion twin | 0.17 (0.10 to 0.24) | 0.06 (0.01 to 0.12) | 24.0 (23.5 to 24.5) | 0.909 (0.891 to 0.928) |

## Trained on randomised doses

| Model | Share of true effect | Wrong-sign windows | RMSE (mg/dL) | Conformal coverage |
|---|---|---|---|---|
| CVAE twin | 0.10 (0.07 to 0.12) | 0.02 (0.00 to 0.06) | 31.6 (29.0 to 34.4) | 0.887 (0.862 to 0.909) |
| Action-residual twin | 0.10 (0.09 to 0.11) | 0.00 (0.00 to 0.00) | 31.4 (28.6 to 34.4) | 0.892 (0.868 to 0.913) |
| Deterministic MLP | 0.47 (0.40 to 0.53) | 0.02 (0.01 to 0.03) | 23.0 (21.2 to 24.9) | – |
| Gaussian MLP | 0.39 (0.34 to 0.45) | 0.02 (0.01 to 0.03) | 23.7 (21.6 to 25.9) | 0.916 (0.893 to 0.931) |
| Transformer, Gaussian head | 0.34 (0.30 to 0.37) | 0.00 (0.00 to 0.00) | 24.4 (22.5 to 26.6) | 0.907 (0.885 to 0.923) |
| Diffusion twin | 0.56 (0.50 to 0.64) | 0.00 (0.00 to 0.00) | 31.5 (29.0 to 33.9) | 0.910 (0.893 to 0.927) |

## Trained on titrated doses

| Model | Share of true effect | Wrong-sign windows | RMSE (mg/dL) | Conformal coverage |
|---|---|---|---|---|
| CVAE twin | 0.05 (0.04 to 0.07) | 0.07 (0.03 to 0.12) | 29.4 (27.0 to 32.0) | 0.890 (0.868 to 0.911) |
| Action-residual twin | 0.09 (0.08 to 0.10) | 0.00 (0.00 to 0.00) | 29.8 (27.2 to 32.5) | 0.893 (0.874 to 0.911) |
| Deterministic MLP | 0.41 (0.34 to 0.48) | 0.03 (0.02 to 0.05) | 22.9 (21.1 to 24.8) | – |
| Gaussian MLP | 0.35 (0.29 to 0.42) | 0.03 (0.01 to 0.05) | 23.0 (21.3 to 24.7) | 0.918 (0.903 to 0.929) |
| Transformer, Gaussian head | 0.30 (0.26 to 0.34) | 0.00 (0.00 to 0.00) | 24.1 (22.4 to 25.8) | 0.907 (0.887 to 0.922) |
| Diffusion twin | 0.59 (0.48 to 0.72) | 0.00 (0.00 to 0.00) | 28.8 (27.0 to 30.7) | 0.914 (0.900 to 0.929) |
