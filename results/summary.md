### Share of the true insulin effect learned (1.00 is correct)

| Model | Training data | Main simulator | UVA/Padova |
|---|---|---|---|
| CVAE twin | routine care | 0.14 | -0.05 |
| CVAE twin | titrated doses | 0.24 | 0.05 |
| CVAE twin | randomised doses | 0.45 | 0.10 |
| AR-Twin | routine care | 0.20 | 0.04 |
| AR-Twin | titrated doses | 0.39 | 0.09 |
| AR-Twin | randomised doses | 0.42 | 0.10 |
| Deterministic MLP | routine care | 1.04 | 0.31 |
| Deterministic MLP | titrated doses | 1.47 | 0.41 |
| Deterministic MLP | randomised doses | 1.91 | 0.47 |

### Closed loop, matched condition: time below 70 mg/dL (%)

| Controller | Main simulator | UVA/Padova |
|---|---|---|
| No corrections | 4.0 | 5.4 |
| PID | 7.3 | 10.7 |
| Twin, no gate | 37.5 | 57.1 |
| Twin, conformal gate | 40.1 | 52.0 |
| Twin, both gates | 6.8 | 8.9 |
| AR-Twin (randomised data), both gates | 4.3 | 10.3 |

### Second round: randomised share needed, dose ranking and alternative gates

| Randomised share | CVAE (main) | Gaussian MLP (main) | CVAE (UVA) | Gaussian MLP (UVA) |
|---|---|---|---|---|
| 0% | 0.14 | 0.82 | -0.05 | 0.13 |
| 2% | 0.17 | 1.52 | -0.02 | 0.30 |
| 5% | 0.19 | 1.59 | -0.01 | 0.45 |
| 10% | 0.22 | 1.67 | 0.00 | 0.51 |
| 25% | 0.28 | 1.77 | 0.05 | 0.57 |
| 50% | 0.39 | 1.77 | 0.10 | 0.57 |
| 100% | 0.45 | 1.88 | 0.09 | 0.43 |

| Gate (with conformal outcome gate) | TBR main (%) | TBR UVA (%) | AUROC falsely-safe (main) |
|---|---|---|---|
| k-NN action support | 5.2 | 9.3 | 0.66 |
| Mahalanobis distance | 8.7 | 15.5 | 0.80 |
| k-NN distance | 4.3 | 10.6 | 0.77 |
| Ensemble disagreement | 27.9 | 39.5 | 0.49 |
| Conformal width | 28.5 | 36.8 | 0.50 |
| PID controller (reference) | 5.3 | 10.4 | - |

Dose ranking of the routine-care CVAE twin against true counterfactuals: Spearman 0.22 (main), -0.13 (UVA/Padova).
