PY ?= python3

.PHONY: test table figures clean

test:
	$(PY) -m pytest tests -q

table:
	$(PY) analysis/multibudget.py results/round3/scores

figures:
	$(PY) analysis/make_roc.py results/round3/scores --out figures/roc.png

clean:
	rm -rf .pytest_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
