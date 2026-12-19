# V5 checks. The default verifies the saved board records without hardware.
PY ?= python3
REPORT := results/hft01_v5/scripts
UNIT := divu dot32 mvu rmsnorm rope swiglu attention
.PHONY: verify unit cache kernel host

verify:
	$(PY) $(REPORT)/reproduce.py

# Shared transformer units use the checked-in vectors. The grouped cache has a separate test.
unit:
	@set -e; mkdir -p build/unit; \
	for t in $(UNIT); do \
	  iverilog -g2012 -Irtl/common -Itb/unit -s tb_$$t -o build/unit/$$t.vvp -f rtl/filelist.f tb/unit/tb_$$t.sv; \
	  vvp -n build/unit/$$t.vvp > build/unit/$$t.log; \
	  grep '^RESULT PASS ' build/unit/$$t.log || { cat build/unit/$$t.log; exit 1; }; \
	done

cache:
	$(PY) python/check_gauresh_rtl.py

kernel:
	$(PY) python/check_grouped_kernel.py

host:
	$(MAKE) -C u55c/host
