PY=python
PIP=pip

.PHONY: venv install lint test run ingest etl

venv:
	$(PY) -m venv .venv

install:
	$(PIP) install -e .

lint:
	$(PY) -m ruff check src tests

test:
	$(PY) -m pytest -q

run:
	cmaps run --config config/experiment.yaml

ingest:
	cmaps ingest --config config/dataset.yaml

etl:
	cmaps etl --config config/dataset.yaml