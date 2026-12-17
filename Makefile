# Short commands for the whole pipeline. Run `make` to list them.
# Windows: install make once with `winget install ezwinports.make`, or run the
# python commands below by hand. Codespaces, Colab, Linux and macOS already have make.

PYTHON ?= python
CACHE  := data/processed/ptbxl_100hz.npz
RAW    := data/ptb-xl/ptbxl_database.csv
MODELS := models/resnet_dropout.pt models/resnet_all.pt models/resnet_I.pt

.DEFAULT_GOAL := help
.PHONY: help install install-train data train eval export samples test api docker

help:
	@echo make install        inference package, API and tests, no PyTorch
	@echo make install-train  pinned training libraries, PyTorch included
	@echo make data           download PTB-XL if needed, unzip, build the cache
	@echo make train          train the three models, GPU recommended, skips ones already trained
	@echo make eval           results, CIs, calibration, subgroups, abstention, failure gallery
	@echo make export         ONNX and int8 export, latency benchmark
	@echo make samples        demo samples and their expected outputs
	@echo make test           pytest, plus the browser parity test if npm is installed
	@echo make api            run the API at http://localhost:8000/docs
	@echo make docker         build the Docker image

install:
	$(PYTHON) -m pip install -e ".[dev,api]"

install-train:
	$(PYTHON) -m pip install -r requirements-train.txt
	$(PYTHON) -m pip install -e ".[train,dev]"

# --- data: each step runs only if its output is missing ---
data: $(CACHE)

$(RAW):
	$(PYTHON) -m training.download

$(CACHE): $(RAW)
	$(PYTHON) -m training.data

# --- training: models/resnet_<leads>.pt for leads = dropout, all, I ---
train: $(MODELS)

models/resnet_%.pt: $(CACHE)
	$(PYTHON) -m training.train --leads $* --epochs 30 --seed 42

# --- evaluation and export ---
eval: $(MODELS)
	$(PYTHON) -m training.report
	$(PYTHON) -m training.subgroups
	$(PYTHON) -m training.abstention_eval
	$(PYTHON) -m training.failures

export: models/resnet_dropout.pt
	$(PYTHON) -m training.export

samples: models/ecg_int8.onnx
	$(PYTHON) -m training.make_samples

models/ecg_int8.onnx: models/resnet_dropout.pt
	$(PYTHON) -m training.export

# --- checks and serving ---
test:
	$(PYTHON) -m pytest -q
	-npm test

api:
	$(PYTHON) -m uvicorn ecg_triage.api:app --port 8000

docker:
	docker build -t ecg-triage .
