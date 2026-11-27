### Share of the true insulin effect learned (1.00 is correct)

| Model | Training data | Main simulator | UVA/Padova |
|---|---|---|---|
| CVAE twin | routine care | 0.14 | -0.05 |
| CVAE twin | titrated doses | 0.24 | 0.06 |
| CVAE twin | randomised doses | 0.44 | 0.09 |
| AR-Twin | routine care | 0.20 | 0.04 |
| AR-Twin | titrated doses | 0.39 | 0.09 |
| AR-Twin | randomised doses | 0.42 | 0.10 |
| Deterministic MLP | routine care | 1.04 | 0.31 |
| Deterministic MLP | titrated doses | 1.47 | 0.41 |
| Deterministic MLP | randomised doses | 1.91 | 0.47 |

### Closed loop, matched condition: time below 70 mg/dL (%)

| Controller | Main simulator | UVA/Padova |
|---|---|---|
| No corrections | 3.9 | 5.3 |
| PID | 7.4 | 10.9 |
| Twin, no gate | 37.0 | 57.2 |
| Twin, conformal gate | 40.0 | 52.1 |
| Twin, both gates | 6.2 | 9.4 |
| AR-Twin (randomised data), both gates | 4.4 | 10.6 |

### Second round: randomised share needed, dose ranking and alternative gates

| Randomised share | CVAE (main) | Gaussian MLP (main) | CVAE (UVA) | Gaussian MLP (UVA) |
|---|---|---|---|---|
| 0% | 0.14 | 0.82 | -0.05 | 0.13 |
| 2% | 0.16 | 1.52 | -0.02 | 0.30 |
| 5% | 0.19 | 1.59 | -0.01 | 0.45 |
| 10% | 0.22 | 1.67 | 0.01 | 0.51 |
| 25% | 0.27 | 1.77 | 0.05 | 0.57 |
| 50% | 0.38 | 1.77 | 0.10 | 0.57 |
| 100% | 0.45 | 1.88 | 0.09 | 0.43 |

| Gate (with conformal outcome gate) | TBR main (%) | TBR UVA (%) | AUROC falsely-safe (main) |
|---|---|---|---|
| k-NN action support | 4.5 | 9.1 | 0.66 |
| Mahalanobis distance | 9.2 | 14.5 | 0.80 |
| k-NN distance | 4.2 | 9.5 | 0.77 |
| Ensemble disagreement | 27.9 | 38.6 | 0.49 |
| Conformal width | 28.7 | 35.9 | 0.50 |
| PID controller (reference) | 5.4 | 9.3 | - |

Dose ranking of the routine-care CVAE twin against true counterfactuals: Spearman 0.23 (main), -0.13 (UVA/Padova).
