# Convenience targets (POSIX make). On hosts without make use: python scripts/run_all.py
PY ?= python
JOBS ?= 8

.PHONY: all model export accuracy vectors test test-quick bench plots summary kernel-sim clean \
        u55c-env u55c-xo u55c-xclbin u55c-host u55c-run

all: model export accuracy vectors test bench plots summary

model:
	$(PY) python/download_model.py
	$(PY) python/baseline.py
	$(PY) python/range_analysis.py
export:
	$(PY) python/export_weights.py
accuracy:
	$(PY) python/evaluate_accuracy.py
vectors:
	$(PY) python/generate_test_vectors.py
test:
	$(PY) scripts/run_tests.py --jobs $(JOBS)
test-quick:
	$(PY) scripts/run_tests.py --unit --integration --quick --jobs $(JOBS)
kernel-sim:
	$(PY) scripts/run_tests.py --kernel
bench:
	$(PY) python/run_benchmarks.py --jobs $(JOBS)
plots:
	$(PY) python/plot_results.py
summary:
	$(PY) python/summarize_results.py

# ---- Alveo U55C (needs Vivado/Vitis/XRT; see docs/u55c_deployment.md) ----
u55c-env:
	u55c/scripts/check_env.sh
u55c-xo:
	u55c/scripts/build_xo.sh all
u55c-xclbin:
	u55c/scripts/build_xclbin.sh ss_llm_bram hw
	u55c/scripts/build_xclbin.sh ss_llm_hbm hw
u55c-host:
	$(MAKE) -C u55c/host
u55c-run:
	u55c/scripts/run_hw.sh ss_llm_bram

clean:
	rm -rf build logs/bench logs/tests logs/integration logs/u55c
