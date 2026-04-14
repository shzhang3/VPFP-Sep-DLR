PYTHON ?= python

.PHONY: install dev test clean paper-figures first-order second-order mixed bump

install:
	$(PYTHON) -m pip install -e .

dev:
	$(PYTHON) -m pip install -e .[dev]

test:
	pytest -q

paper-figures:
	$(PYTHON) scripts/reproduce_paper_figures.py

first-order:
	$(PYTHON) scripts/run_first_order.py

second-order:
	$(PYTHON) scripts/run_second_order.py

mixed:
	$(PYTHON) scripts/run_mixed_regime.py

bump:
	$(PYTHON) scripts/run_bump_on_tail.py

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist *.egg-info
