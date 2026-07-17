# SkySentry build/run entry points.
# Compatible with the stock macOS GNU make 3.81; no 4.x features.

SHELL := /bin/bash

VENV    := .venv
PY      := $(VENV)/bin/python
PYTHON  ?= python3.13
# Absolute path: macOS ships make 3.81, whose direct-exec fast path resolves
# commands against its *startup* PATH, ignoring an exported override.
CARGO   ?= $(HOME)/.cargo/bin/cargo
CORE    := core/target/release/skysentry-core
PYO3ENV := PYO3_PYTHON=$(abspath $(PY))
SPEED   ?= 10

.PHONY: help setup venv data build train train-synth demo demo-synth test lint fmt proto clean

help:
	@echo "make setup       - venv + deps, release build, download flight logs (~72 MB)"
	@echo "make train       - capture windows from the real flights, train + calibrate"
	@echo "make demo        - replay held-out real flight with injected faults (SPEED=$(SPEED))"
	@echo "make train-synth - same pipeline on generated flights (no downloads needed)"
	@echo "make demo-synth  - demo on an unseen synthetic flight"
	@echo "make test        - cargo test + pytest"
	@echo "make lint        - clippy, rustfmt, ruff, mypy"
	@echo "make proto       - regenerate Python protobuf code (Rust regenerates on build)"

setup: venv build data

venv:
	test -x $(PY) || uv venv $(VENV) --python $(PYTHON) || $(PYTHON) -m venv $(VENV)
	uv pip install --python $(PY) -e "./ml[replay,dev]" \
		|| $(PY) -m pip install -e "./ml[replay,dev]"

data:
	bash tools/get_data.sh data

build:
	$(PYO3ENV) $(CARGO) build --release --manifest-path core/Cargo.toml

# Training data is captured through the release service (same ingest path as
# live scoring): dense stride for training volume, production stride for
# calibration, one capture per flight.
train: build
	$(PY) tools/capture.py --log data/mic_train_deb9e967.ulg  --out data/capture/real_train1_s4.pb --stride 4 --speed 40
	$(PY) tools/capture.py --log data/mic_train_deb9e967.ulg  --out data/capture/real_val1_s16.pb --stride 16 --speed 40
	$(PY) tools/capture.py --log data/mic_train2_4f1bc6e0.ulg --out data/capture/real_train2_s4.pb --stride 4 --speed 40
	$(PY) tools/capture.py --log data/mic_train2_4f1bc6e0.ulg --out data/capture/real_val2_s16.pb --stride 16 --speed 40
	$(PY) tools/capture.py --log data/fr_check_092ff134.ulg   --out data/capture/real_check_other_s16.pb --stride 16 --speed 40
	$(PY) -m skysentry_ml.train \
		--train-windows data/capture/real_train1_s4.pb data/capture/real_train2_s4.pb \
		--val-windows   data/capture/real_val1_s16.pb  data/capture/real_val2_s16.pb \
		--check-windows data/capture/real_check_other_s16.pb \
		--model-dir models/real

# Synthetic pipeline: train on one generated flight, calibrate on a separate
# long one (enough windows to certify the FP budget with the quantile method).
train-synth: build
	$(PY) tools/capture.py --synth 1800 --seed 1 --out data/capture/synth_train_s4.pb --stride 4 --speed 40
	$(PY) tools/capture.py --synth 3900 --seed 2 --out data/capture/synth_val_s16.pb --stride 16 --speed 40
	$(PY) -m skysentry_ml.train \
		--train-windows data/capture/synth_train_s4.pb \
		--val-windows   data/capture/synth_val_s16.pb \
		--val-mode full \
		--model-dir models/synth

demo: build
	@test -f models/real/calibration.json || { echo "models/real missing - run 'make train' first"; exit 1; }
	$(PY) tools/demo.py --log data/mic_demo_b0b601a4.ulg --model-dir models/real --speed $(SPEED)

demo-synth: build
	@test -f models/synth/calibration.json || { echo "models/synth missing - run 'make train-synth' first"; exit 1; }
	$(PY) tools/demo.py --synth 480 --seed 11 --model-dir models/synth --speed $(SPEED)

test: build
	$(PYO3ENV) $(CARGO) test --manifest-path core/Cargo.toml
	cd ml && ../$(PY) -m pytest tests

lint:
	$(CARGO) fmt --manifest-path core/Cargo.toml -- --check
	$(PYO3ENV) $(CARGO) clippy --manifest-path core/Cargo.toml --all-targets -- -D warnings
	$(VENV)/bin/ruff check ml tools
	$(VENV)/bin/mypy --config-file mypy.ini

fmt:
	$(CARGO) fmt --manifest-path core/Cargo.toml
	$(VENV)/bin/ruff check --fix ml tools
	$(VENV)/bin/ruff format ml tools

proto:
	protoc -I proto --python_out=ml/src/skysentry_ml/gen --pyi_out=ml/src/skysentry_ml/gen \
		proto/skysentry/v1/telemetry.proto

clean:
	rm -rf core/target data/capture runs
