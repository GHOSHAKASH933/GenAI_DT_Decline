# When a digital twin should decline to answer

Code and results for the paper *When a Digital Twin Should Decline to Answer: Treatment-Effect Validity, Positivity and Calibrated Abstention in Generative Digital Twins* (Akash Ghosh).

Generative models are often proposed as the engine of clinical digital twins. A twin that can sample many possible futures for a patient looks like a simulator, and it gets asked simulator questions: what happens if we give this dose? This repository tests whether a generative twin can answer that question, using insulin dosing in diabetes as the example.

Short answer: it usually can't, and the standard uncertainty checks won't tell you. A conditional VAE twin trained on routine care records learns only about a seventh of the true insulin effect, yet its conformal prediction intervals are well calibrated. In closed-loop simulation that twin causes more hypoglycaemia than giving no correction doses at all. What fixes it is letting the twin refuse doses that its training data never covered.

Everything in the paper, every table, figure and number in the text, is produced by the scripts here.

## Main results

All intervals are bootstrap 95% intervals over 8 seeds.

**Simulation (true effect known by construction)**

| Model and training data | Share of the true insulin effect recovered |
|---|---|
| CVAE twin, observational records | 0.14 (0.09 to 0.18) |
| CVAE twin, randomised doses | 0.45 (0.39 to 0.50) |
| Deterministic MLP, randomised doses | 1.91 (1.80 to 2.03) |

The simulated patients lose 11.5 mg/dL of glucose per unit of insulin on average. The observational twin believes it is closer to 1.5. Its conformal intervals still reach 0.888 coverage against a 0.90 target, so calibration alone gives no warning.

| Controller (5 simulated days, matched physiology) | Time below 70 mg/dL (%) | Time in range (%) | Correction insulin (U) |
|---|---|---|---|
| No corrections | 4.0 | 92.2 | 0.0 |
| PID controller | 7.3 | 91.2 | 15.4 |
| Twin, no gate | 37.5 | 61.8 | 86.6 |
| Twin, conformal gate only | 40.1 | 59.1 | 94.4 |
| Twin, conformal + action-support gate | 6.8 | 91.4 | 9.1 |
| Action-residual twin (randomised data), both gates | 4.3 | 92.7 | 2.9 |

Adding the safety features found in commercial pumps (an insulin-on-board limit and a predictive low-glucose suspend) to the ungated twin brings time below range down from 37.6% to 21.9%. That still leaves it well short of the gated twin. Bounding the dose doesn't help when the twin's idea of what insulin does is wrong.

**Real patient data (ShanghaiT1DM / ShanghaiT2DM, 112 patients)**

- Forecasting: ridge regression (27.7 mg/dL RMSE over two hours) and an MLP (27.1) beat both generative twins (about 33).
- The raw records associate each unit of insulin with glucose 2.4 mg/dL *higher* two hours later, because insulin is given when glucose is about to rise. Models trained on these records pick up the confounding: the MLP and the CVAE learn the wrong sign in all 8 splits. The action-residual twin, whose effect term can't go negative, gets the right sign in 8 of 8, but the effect it learns is tiny.
- A 2-unit dose passes the action-support test in only 4.7% of situations, so a gated twin would decline most dosing questions on this data.
- Pooled conformal coverage looks fine overall (0.887), but type 1 patients are covered at only 0.776. Calibrating each diabetes type separately brings them to 0.867.

**New: does the closed loop hold on every site?**

The main closed-loop tables use the first 10 of the 18 test patients in each seed, who come from 4 of the 6 sites. `genai_dt/loop_all.py` reruns the closed loop on all 18 (`results/loop_all.json`, summary in `results/loop_all_report.json`, logs `results/rerun_loop_all_*.log`). Time below 70 mg/dL, mean over 8 seeds:

| Controller | All 18 patients | The 8 patients left out before | Left out, with unseen exercise |
|---|---|---|---|
| PID | 8.4% | 9.8% | 15.1% |
| Twin, no gate | 38.2% | 39.2% | 43.0% |
| Twin, both gates | 7.0% | 7.8% | 12.5% |
| AR-Twin, both gates | 3.8% | 3.1% | 7.8% |

The gated twin is below the ungated twin and PID in 8 of 8 seeds, on all patients and on those left out. On the first 10 patients the first arms reproduce the stored runs exactly; later twin arms differ by sampling noise only (mean shift at most 1.1 percentage points), because the twin's random stream advances further when more patients are simulated.

**New: does this generalise beyond the CVAE? (E6, simulation)**

E6 runs six model families through the effect-recovery protocol of E1, on the same cohorts, splits, seeds and probe windows. Its CVAE, action-residual twin and MLP cells reproduce E1 (mean ratios within 0.04, seed-by-seed correlation 0.97 to 1.00; see `results/generality_tex.txt`). Share of the true insulin effect recovered, mean over 8 seeds with bootstrap 95% intervals:

| Model | Observational records | Randomised doses | Titrated doses | Conformal coverage (observational) |
|---|---|---|---|---|
| CVAE twin | 0.14 (0.09 to 0.18) | 0.45 (0.40 to 0.49) | 0.24 (0.20 to 0.28) | 0.887 |
| Action-residual twin | 0.19 (0.15 to 0.24) | 0.42 (0.37 to 0.46) | 0.38 (0.33 to 0.43) | 0.883 |
| Deterministic MLP | 1.01 (0.82 to 1.23) | 1.91 (1.79 to 2.02) | 1.44 (1.26 to 1.66) | – |
| Gaussian MLP | 0.87 (0.68 to 1.06) | 1.90 (1.79 to 2.03) | 1.46 (1.28 to 1.69) | 0.888 |
| Transformer, Gaussian head | 0.98 (0.78 to 1.22) | 1.79 (1.67 to 1.91) | 1.39 (1.25 to 1.54) | 0.894 |
| Diffusion twin | 1.36 (1.18 to 1.55) | 2.06 (1.92 to 2.18) | 2.25 (2.06 to 2.44) | 0.898 |

What this shows, and what it changes:

- The severe under-estimate is specific to the two latent-variable twins. Every latent-free model, probabilistic or not, recovers far more of the effect from the same observational records: more than the CVAE in 8 of 8 seeds (Wilcoxon p = 0.0078, the smallest possible with 8 seeds). In this simulator, confounding in routine-care records is not what stops a twin learning the effect. The CVAE's latent is.
- Latent-free models fitted to explored doses over-estimate the effect, by 1.4 to 2.3 times. The paper already reported this for the MLP, and E6 shows it for the Gaussian MLP, Transformer and diffusion twin as well. A twin that over-estimates insulin's effect would under-dose in closed loop, the opposite error from the CVAE's.
- The paper's central claim holds for every family. Split-conformal coverage stays between 0.87 and 0.90 whether the model is seven times too small or twice too large on the insulin effect (full table, including coverage under each training regime, in `results/generality.md`). Calibration does not detect a wrong treatment effect in either direction.

**E6 on UVA/Padova** (`genai_dt/generality_uva.py`, `results/generality_uva.json`, `results/generality_uva.md`, `results/generality_uva_tex.txt`). The same six families, recipes and probe windows on the 30 UVA/Padova patients (true effect 22.5 mg/dL per unit). The retrained CVAE, action-residual twin and MLP reproduce the earlier UVA/Padova run to within 0.004. With randomised or titrated doses every latent-free model again recovers more than the CVAE (8 of 8 seeds each): 0.34 to 0.56 on randomised doses against 0.10. But nothing overshoots (largest 0.59), and from routine-care records every family learns little (0.07 to 0.31; the Gaussian MLP and Transformer are not reliably above the CVAE). Coverage stays between 0.887 and 0.927.

**E6 on the real records (R5)** (`realdata/real_generality.py`, `results/real_generality.json`, `results/real_generality_tex.txt`). The same six families on the Shanghai records, with the splits and probe windows of the other real-data analyses. The retrained CVAE, action-residual twin and MLP reproduce `results/real_results.json` to within 0.07 mg/dL per IU. The latent-free models' gains do not survive confounded records. The Gaussian MLP (-3.54), Transformer (-2.62) and diffusion twin (-2.44 mg/dL per IU) all learn that insulin raises glucose, in 8 of 8 splits, as the MLP (-4.03) does, while the CVAE learns -0.41 and only the action-residual twin, whose effect term cannot be negative, gets the expected sign (0.09). The latent-free models forecast better (RMSE 27.2 to 27.6 against 32.9 mg/dL) and are as well calibrated (coverage 0.878 to 0.895), so neither metric reveals the wrong sign.

**A doubly robust baseline (R6)** (`genai_dt/dr_baseline.py`, `realdata/real_dr.py`, `analysis/dr_report.py`, `results/dr_main.json`, `results/dr_uva.json`, `results/real_dr.json`, `results/dr_tex.txt`). Double machine learning (partially linear model, patient-level cross-fitting, ridge or gradient-boosted nuisances, cluster-robust standard errors) estimates the average insulin effect directly, without a twin, on the training data of each seed. On the main simulator it estimated 0.81 to 1.34 of the true effect in every data regime, including routine care (1.34 and 1.29), where the CVAE twin learned 0.14. On UVA/Padova it estimated only 0.08 to 0.19 even from randomised doses, so the recorded two-hour windows carry much less than the reference effect there. On the real records it learned the wrong sign in 8 of 8 splits (-1.66 and -1.79 mg/dL per IU), and in windows with no meal within two hours either side, which hold only correction doses, -3.95, essentially the raw association (-4.03): the confounding there is by something the records do not contain.

**A second real cohort (R7)** (`realdata/hupa.py`, `--cohort hupa` in `realdata/real_generality.py` and `realdata/real_dr.py`, `results/hupa_generality.json`, `results/hupa_dr.json`, `results/hupa_cohort.json`). HUPA-UCM (25 adults with type 1 diabetes, FreeStyle Libre 2, free-living, CC BY 4.0; see `data/README.md`), read onto the same 15-minute grid with provider-interpolated CGM values removed, bolus insulin as the action, meals as events and the first 14 days per patient; 19 patients remain. Confounding is much weaker than in Shanghai (raw association -0.43 against -2.41 mg/dL per IU). Double machine learning no longer finds the wrong sign: 0.69 over all windows and 2.83 (0.93 to 4.84) for correction doses with ridge nuisances, positive in 7 of 8 splits but varying widely between them. The six model families still learn almost nothing (-1.16 to 0.43; the Transformer has the wrong sign in 7 of 8 splits), with coverage 0.90 to 0.91.

<p align="center">
  <img src="results/figures/fig7_generality.png" width="85%"><br>
  <em>E6: insulin effect recovered by six model families under three data regimes (1 = correct).</em>
</p>

<p align="center">
  <img src="results/figures/fig1_treatment_effect.png" width="85%"><br>
  <em>Share of the true insulin effect each model recovers in simulation.</em>
</p>

<p align="center">
  <img src="results/figures/fig3_closed_loop.png" width="85%"><br>
  <em>Closed-loop results without (top) and with (bottom) unseen exercise.</em>
</p>

<p align="center">
  <img src="results/figures/fig6_real_data.png" width="85%"><br>
  <em>Real records: learned insulin effect, and conformal coverage by diabetes type.</em>
</p>

## What is in the repository

```
genai_dt/                 core package
  simulator.py            virtual patients (Bergman minimal model with meal absorption
                          and subcutaneous insulin kinetics); measures each patient's
                          true insulin response by running them twice
  data.py                 windowing and patient-level splits
  models.py               CVAE twin, action-residual twin, MLP, edge student, baselines
  federated.py            FedAvg and per-site fine-tuning
  conformal.py            split-conformal gate on the two-hour glucose minimum
  intervention.py         randomised vs titrated dose exploration, action-support gate,
                          dose-response probe
  control.py              basal, PID and twin-based controllers, glycaemic metrics
  experiments.py          main simulation study (effect recovery, forecasting,
                          calibration, closed loop, edge distillation)
  support_analysis.py     which doses the support gate allows, by training data
  robustness.py           ungated twin with standard pump safeguards
  loop_all.py             closed loop on all 18 test patients (every site)
  generality.py           E6: effect recovery and calibration for six model families
                          (CVAE, action-residual twin, MLP, Gaussian MLP, Transformer,
                          diffusion twin) under three data regimes
  generality_uva.py       E6 on the UVA/Padova simulator
  uva.py                  UVA/Padova 2008 model (equations of simglucose 0.2.11),
                          fixed-step RK4; validate() compares it with simglucose
  experiments_uva.py      the main study repeated on the 30 UVA/Padova patients
  dr_baseline.py          doubly robust (DML) estimate of the insulin effect (R6), --sim main | uva
  mechanism.py            KL-weight, latent-size, Gaussian-MLP and ensemble ablations,
                          propensity weighting, gate-sensitivity sweep
  extension.py            randomised-data mixing curve, dose ranking against true
                          counterfactuals, alternative gates, latent diagnostics
                          (--sim main | uva)
realdata/
  shanghai.py             loader for the ShanghaiT1DM/T2DM Excel files
  real_experiments.py     forecasting, calibration, action support and learned
                          insulin effect on real records
  real_generality.py      the six model families of E6 on the real records (R5)
  real_dr.py              doubly robust (DML) estimate of the insulin effect on the real records (R6)
  hupa.py                 loader for the second real cohort, HUPA-UCM (R7; --cohort hupa)
analysis/
  analyse.py              statistics (Wilcoxon, Holm, bootstrap CIs, power check)
  figures.py              simulation figures
  real_figure.py          real-data figure
  generality_report.py    E6 table (results/generality.md) and figure
  dr_report.py            R6 table rows (results/dr_tex.txt) and summary
  merge_runs.py           merges result files from parallel runs
paper2/
  figures_p2.py           UVA/Padova, mechanism and gate-sensitivity figures
  figures_ext.py          mixing-curve and alternative-gate figures
  ext_tables.py           LaTeX tables of the extension experiments
  summarise.py            headline numbers of all simulation studies as Markdown
tests/                    unit tests of the simulator, windowing, effect probe,
                          conformal and support gates, plus an end-to-end E6 run
results/                  the result files behind the paper, and all figures
data/                     put the Shanghai dataset here (not redistributed)
```

## Setup

Python 3.10 or newer. A CPU is enough; nothing uses a GPU.

```bash
pip install -r requirements.txt
```

## Reproducing the results

Run everything from the repository root. The times below are for two CPU cores.

**1. Main simulation study** (5 to 10 minutes per seed)

```bash
python -m genai_dt.experiments --seeds 8 --out results/results.json
```

For a one-minute check that everything works:

```bash
python -m genai_dt.experiments --quick --seeds 1 --out results/quick.json
```

**2. Supplementary simulation analyses**

```bash
python -m genai_dt.support_analysis --seeds 8      # which doses the gate allows
python -m genai_dt.robustness --seeds 8            # ungated twin + pump safeguards
python -m genai_dt.loop_all --seeds 8              # closed loop on every test patient
python analysis/loop_all_report.py results/loop_all.json results/results.json
```

**3. UVA/Padova replication, ablations and the second round of experiments**

```bash
python -m genai_dt.experiments_uva --seeds 8       # results/uva_results.json
python -m genai_dt.mechanism --seeds 8             # results/mechanism.json
python -m genai_dt.extension --sim main --seeds 0-7
python -m genai_dt.extension --sim uva --seeds 0-7
python -c "from genai_dt import uva; print(uva.validate())"   # port vs simglucose, mg/dL
```

The UVA/Padova port needs `simglucose==0.2.11` (in `requirements.txt`) for the patient parameters. On one adult over 24 hours with meals and boluses it differs from simglucose by at most 0.0006 mg/dL.

**4. Real patient data** (about 70 seconds per seed)

Download the ShanghaiT1DM and ShanghaiT2DM datasets from figshare (https://doi.org/10.6084/m9.figshare.c.6310860) and unzip them into `data/` so that you have `data/Shanghai_T1DM/` and `data/Shanghai_T2DM/`. Then:

```bash
python realdata/real_experiments.py --seeds 8
python realdata/real_generality.py --seeds 8          # six model families (R5), about 7 minutes per seed
python analysis/real_generality_report.py
python realdata/real_dr.py --seeds 8                 # doubly robust estimate (R6), about 1 minute per seed
python -m genai_dt.dr_baseline --sim main --seeds 8  # R6 on the simulators, about 5 minutes per seed
python -m genai_dt.dr_baseline --sim uva --seeds 8
python analysis/dr_report.py
python realdata/real_dr.py --cohort hupa --seeds 8 --out results/hupa_dr.json                # R7, about 1 minute per seed
python realdata/real_generality.py --cohort hupa --seeds 8 --out results/hupa_generality.json # R7, about 2 minutes per seed
```

**5. Does the failure generalise beyond the CVAE? (E6)**

```bash
make generality      # 8 seeds in 4 parallel processes, then merges them
python analysis/generality_report.py
python -m genai_dt.generality_uva --out results/generality_uva.json   # same on UVA/Padova
python analysis/generality_report.py results/generality_uva.json
python analysis/generality_tex.py results/generality_uva.json results/uva_results.json
```

**6. Statistics and figures**

```bash
python analysis/analyse.py          # prints every comparison reported in the paper
python analysis/figures.py          # simulation figures -> results/figures/
python analysis/real_figure.py      # real-data figure  -> results/figures/
python paper2/figures_p2.py         # UVA/Padova, mechanism, sensitivity figures
python paper2/figures_ext.py        # mixing curve and alternative gates
python paper2/summarise.py          # headline numbers as Markdown
```

The result files used in the paper are already in `results/`, so step 6 works without rerunning anything.

**Tests**

```bash
make test-fast       # unit tests, a few seconds
make test            # adds short end-to-end runs of E6 and the extension experiments, about two minutes
```

The same tests run on every push through GitHub Actions (`.github/workflows/ci.yml`).

## Design choices worth knowing about

- **Splits are by patient, never by time window.** No patient appears in both training and test data.
- **The true insulin effect is measured, not assumed.** `simulator.measure_sensitivity` runs each simulated patient with and without a unit dose under identical meals and noise, and therapy parameters are derived from that measurement.
- **Dose randomisation matters.** `intervention.randomised_dose_policy` can draw the dose size independently of the patient's state (identifies the effect) or scale it to current glucose (looks safer, but doesn't). Both are reported.
- **No underpowered significance tests.** With 8 seeds the smallest possible Wilcoxon p-value is 0.0078. `analysis/analyse.py` flags any comparison with too few seeds to reach significance.
- **Closed-loop runs are seeded with `zlib.crc32`, not Python's `hash()`,** which is salted per process for strings. All stored results in `results/` were regenerated with this seeding (8 seeds each), so a rerun should match them up to small floating-point differences between machines and library versions. The logs of that run are `results/rerun_*.log`, with `rerun_driver.log` listing the seed count of every result file. A few jobs ran out of memory while many ran in parallel and were rerun on their own; `rerun_gen_0.log` still shows the first, failed attempt.
- **The real-data section can't test closed-loop control.** That would mean dosing real patients. It tests forecasting, calibration, action support and the direction of the learned insulin effect.

## Limitations

The closed-loop experiments run on a simplified Bergman-type simulator and on an open-source port of the UVA/Padova 2008 model, not the FDA-accepted commercial simulator, and say nothing about clinical safety. The Shanghai records come from one city, include only 12 type 1 patients, record meals without carbohydrate amounts, and have no ground truth for the insulin effect. Federated averaging here has no formal privacy guarantee. The paper discusses each of these.

## Citation

If you use this code, please cite the paper and the dataset:

```bibtex
@unpublished{ghosh2026decline,
  title  = {When a Digital Twin Should Decline to Answer: Treatment-Effect Validity,
            Positivity and Calibrated Abstention in Generative Digital Twins},
  author = {Ghosh, Akash},
  note   = {Manuscript},
  year   = {2026}
}

@article{zhao2023chinese,
  title   = {Chinese diabetes datasets for data-driven machine learning},
  author  = {Zhao, Qinpei and Zhu, Jinhao and Shen, Xuan and Lin, Chuwen and Zhang, Yinjia
             and Liang, Yuxiang and Cao, Baige and Li, Jiangfeng and Liu, Xiang and Rao, Weixiong
             and Wang, Congrong},
  journal = {Scientific Data},
  volume  = {10},
  year    = {2023},
  doi     = {10.1038/s41597-023-01940-7}
}
```

## Companion paper

The benchmark paper *Generative Digital Twins for Glucose Forecasting: A Reproducible Benchmark against Transformer and
Diffusion Models on Real Patient Data* (Ghosh; code in the separate repository `GenAI_DT_Glucose`) compares 13
forecasters on the Shanghai records for accuracy, probabilistic quality, hypoglycaemia prediction and scenario
realism. This repository asks a different question: whether a generative twin learns the causal effect of insulin,
and whether it can be trusted to choose doses. It answers that mainly in simulation, where the true effect is known.
The two papers share the data loader and the CVAE implementation. They do not share experiments, tables or figures.
E6 reuses the benchmark's Transformer and diffusion recipes so the two papers' models are comparable.

## Development note

Parts of the code (including E6 and the tests) and the manuscript were developed with the help of an AI assistant (Claude, Anthropic). All reported results come from running the code in this repository.

## Contact

Akash Ghosh, Centre for Artificial Intelligence and Machine Learning, Indian Statistical Institute, Kolkata.
