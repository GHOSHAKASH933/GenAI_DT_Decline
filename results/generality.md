# E6: does the effect-recovery failure generalise beyond the CVAE?

Mean over 8 seeds with bootstrap 95% intervals. True insulin effect of the test patients: 11.5 mg/dL per unit. Ratio = learned effect / true effect (1 is correct, 0 is no effect, below 0 is the wrong sign). Coverage = split-conformal coverage of the two-hour glucose minimum, target 0.90, calibrated and tested on routine-care windows.


## Trained on observational

| Model | Share of true effect | Wrong-sign windows | RMSE (mg/dL) | Conformal coverage |
|---|---|---|---|---|
| CVAE twin | 0.14 (0.09 to 0.18) | 0.05 (0.01 to 0.11) | 25.3 (24.1 to 26.6) | 0.887 (0.862 to 0.912) |
| Action-residual twin | 0.19 (0.15 to 0.24) | 0.00 (0.00 to 0.00) | 25.6 (24.4 to 27.0) | 0.883 (0.862 to 0.904) |
| Deterministic MLP | 1.01 (0.82 to 1.23) | 0.06 (0.02 to 0.11) | 15.1 (13.9 to 16.6) | – |
| Gaussian MLP | 0.87 (0.68 to 1.06) | 0.06 (0.03 to 0.10) | 15.0 (13.8 to 16.3) | 0.888 (0.871 to 0.905) |
| Transformer, Gaussian head | 0.98 (0.78 to 1.22) | 0.01 (0.00 to 0.03) | 15.6 (14.5 to 16.9) | 0.894 (0.873 to 0.912) |
| Diffusion twin | 1.36 (1.18 to 1.55) | 0.00 (0.00 to 0.00) | 20.7 (19.8 to 21.8) | 0.898 (0.882 to 0.913) |

## Trained on randomised doses

| Model | Share of true effect | Wrong-sign windows | RMSE (mg/dL) | Conformal coverage |
|---|---|---|---|---|
| CVAE twin | 0.45 (0.40 to 0.49) | 0.00 (0.00 to 0.00) | 32.3 (30.0 to 34.8) | 0.872 (0.839 to 0.898) |
| Action-residual twin | 0.42 (0.37 to 0.46) | 0.00 (0.00 to 0.00) | 31.7 (29.8 to 33.9) | 0.878 (0.845 to 0.903) |
| Deterministic MLP | 1.91 (1.79 to 2.02) | 0.00 (0.00 to 0.00) | 18.8 (17.6 to 20.2) | – |
| Gaussian MLP | 1.90 (1.79 to 2.03) | 0.00 (0.00 to 0.00) | 18.2 (17.0 to 19.5) | 0.891 (0.868 to 0.911) |
| Transformer, Gaussian head | 1.79 (1.67 to 1.91) | 0.00 (0.00 to 0.00) | 18.7 (17.4 to 20.2) | 0.890 (0.859 to 0.915) |
| Diffusion twin | 2.06 (1.92 to 2.18) | 0.00 (0.00 to 0.00) | 24.3 (23.3 to 25.4) | 0.887 (0.872 to 0.901) |

## Trained on titrated doses

| Model | Share of true effect | Wrong-sign windows | RMSE (mg/dL) | Conformal coverage |
|---|---|---|---|---|
| CVAE twin | 0.24 (0.20 to 0.28) | 0.00 (0.00 to 0.00) | 29.3 (27.3 to 31.6) | 0.877 (0.841 to 0.904) |
| Action-residual twin | 0.38 (0.33 to 0.43) | 0.00 (0.00 to 0.00) | 29.2 (27.3 to 31.2) | 0.877 (0.841 to 0.904) |
| Deterministic MLP | 1.44 (1.26 to 1.66) | 0.01 (0.00 to 0.01) | 18.1 (17.0 to 19.3) | – |
| Gaussian MLP | 1.46 (1.28 to 1.69) | 0.01 (0.00 to 0.01) | 17.7 (16.5 to 18.9) | 0.887 (0.862 to 0.910) |
| Transformer, Gaussian head | 1.39 (1.25 to 1.54) | 0.00 (0.00 to 0.00) | 18.3 (16.9 to 19.8) | 0.882 (0.853 to 0.907) |
| Diffusion twin | 2.25 (2.06 to 2.44) | 0.00 (0.00 to 0.00) | 22.1 (20.9 to 23.5) | 0.898 (0.883 to 0.912) |
