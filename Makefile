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

.PHONY: test test-fast quick experiments generality real analysis
