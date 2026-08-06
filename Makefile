.PHONY: help setup run test notebook lint clean all

PY := .venv/bin/python
EXPORT := PYTHONPATH=src

help:
	@echo "make setup     create .venv and install pinned dependencies"
	@echo "make run       reproduce every figure and number (writes figures/, results/)"
	@echo "make test      run the test suite"
	@echo "make notebook  rebuild and execute the narrative notebook"
	@echo "make all       setup -> test -> run -> notebook"
	@echo "make clean     remove generated outputs (keeps DataCache/)"

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

run:
	$(EXPORT) $(PY) scripts/run_all.py

# Smaller active-learning experiment; everything else identical.
run-quick:
	$(EXPORT) $(PY) scripts/run_all.py --quick

test:
	$(EXPORT) $(PY) -m pytest tests/ -q

notebook:
	$(EXPORT) $(PY) scripts/build_notebook.py
	$(EXPORT) $(PY) -m jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=1200 \
		notebooks/perovskite_photocatalyst_screening.ipynb

all: setup test run notebook

clean:
	rm -rf figures/*.png results/*.csv results/*.json results/*.npy
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
