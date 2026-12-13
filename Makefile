# CardioVision AI — common commands. Run `make help`.
PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: help setup setup-ml backend frontend dev test build datasets synthetic train-pinn clean

help:
	@echo "make setup      - create .venv, install backend + frontend dependencies"
	@echo "make setup-ml   - add PyTorch + MONAI (segmentation and PINN training)"
	@echo "make backend    - API on http://localhost:8000 (docs at /docs)"
	@echo "make frontend   - web app on http://localhost:5173"
	@echo "make dev        - both at once"
	@echo "make test       - backend test suite"
	@echo "make build      - production frontend build (served by the backend)"
	@echo "make datasets   - download HVSMR-2.0 (see docs/DATASETS.md for the rest)"
	@echo "make synthetic  - generate 300 synthetic CHD phantoms for pretraining"

setup:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r backend/requirements-dev.txt
	cd frontend && npm install

setup-ml:
	$(BIN)/pip install -r backend/requirements-ml.txt

backend:
	cd backend && ../$(BIN)/uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

dev:
	$(MAKE) -j2 backend frontend

test:
	cd backend && ../$(BIN)/python -m pytest -q

build:
	cd frontend && npm run build

datasets:
	$(BIN)/python scripts/download_datasets.py hvsmr2

synthetic:
	cd backend && ../$(BIN)/python -m ml.segmentation.generate_synthetic --n 300

train-pinn:
	cd backend && ../$(BIN)/python -m ml.hemodynamics.train_pinn --iters 20000

clean:
	rm -rf frontend/dist backend/.pytest_cache
