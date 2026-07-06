# Convenience targets. Run `make help` for the list.

.PHONY: help setup install test quick experiment app download-afdb clean

help:
	@echo "make setup        create venv + install (editable) with all extras"
	@echo "make test         run the test suite"
	@echo "make quick        fast synthetic smoke run of the full pipeline"
	@echo "make experiment   full run (uses real data if downloaded, else synthetic)"
	@echo "make app          launch the Streamlit demo"
	@echo "make download-afdb  download MIT-BIH AF DB (small, real data)"
	@echo "make clean        remove caches and artifacts"

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install -U pip && pip install -e ".[deep,data,app,dev]"
	@echo "Activate with: source .venv/bin/activate"

install:
	pip install -e ".[deep,data,app,dev]"

test:
	pytest -q

quick:
	python scripts/02_run_experiment.py --config configs/default.yaml --quick

experiment:
	python scripts/02_run_experiment.py --config configs/default.yaml

app:
	streamlit run app/streamlit_app.py

download-afdb:
	python scripts/01_download_data.py --source mitbih_afdb

clean:
	rm -rf artifacts/* .pytest_cache **/__pycache__
	@echo "cleaned"
