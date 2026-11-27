PY ?= python

test:            ## unit tests and a small end-to-end run of the generality experiment
	$(PY) -m pytest -q

test-fast:       ## unit tests only (a few seconds)
	$(PY) -m pytest -q -m "not slow"

quick:           ## one-minute check of the main simulation study
	$(PY) -m genai_dt.experiments --quick --seeds 1 --out results/quick.json

experiments:     ## main simulation study and supplements, 8 seeds (several hours on 2 CPU cores)
	$(PY) -m genai_dt.experiments --seeds 8 --out results/results.json
	$(PY) -m genai_dt.support_analysis --seeds 8
	$(PY) -m genai_dt.robustness --seeds 8

uva:             ## the main study on the UVA/Padova simulator, 8 seeds
	$(PY) -m genai_dt.experiments_uva --seeds 8

mechanism:       ## latent ablations, propensity weighting and gate sensitivity, 8 seeds
	$(PY) -m genai_dt.mechanism --seeds 8

extension:       ## mixing curve, dose ranking, alternative gates; both simulators in parallel
	$(PY) -m genai_dt.extension --sim main --seeds 0-7 & 	$(PY) -m genai_dt.extension --sim uva --seeds 0-7 & 	wait

generality:      ## E6: effect recovery and calibration across six model families, 8 seeds in 4 processes
	$(PY) -m genai_dt.generality --start 0 --seeds 2 --out results/generality_0.json & \
	$(PY) -m genai_dt.generality --start 2 --seeds 2 --out results/generality_1.json & \
	$(PY) -m genai_dt.generality --start 4 --seeds 2 --out results/generality_2.json & \
	$(PY) -m genai_dt.generality --start 6 --seeds 2 --out results/generality_3.json & \
	wait
	$(PY) analysis/merge_runs.py results/generality.json results/generality_[0-3].json

real:            ## real-data analyses (needs the Shanghai files in data/)
	$(PY) realdata/real_experiments.py --seeds 8

analysis:        ## statistics and figures from results/*.json (no training)
	$(PY) analysis/analyse.py
	$(PY) analysis/figures.py
	$(PY) analysis/real_figure.py
	$(PY) analysis/generality_report.py
	$(PY) analysis/generality_tex.py
	$(PY) paper2/figures_p2.py
	$(PY) paper2/figures_ext.py
	$(PY) paper2/summarise.py > results/summary.md

.PHONY: test test-fast quick experiments uva mechanism extension generality real analysis
