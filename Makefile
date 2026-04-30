# ASI Broca Lab — convenience targets

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

# quick | standard | nlp (see asi_broca_core/benchmarks/__main__.py)
BENCHMARK_PRESET ?= quick
# Default: Meta Llama 3.2 1B Instruct (gated — set HF_TOKEN). Use BENCHMARK_MODEL=gpt2 for smoke without auth.
BENCHMARK_MODEL ?= meta-llama/Llama-3.2-1B-Instruct

.PHONY: help install benchmark benchmark-deps test

.DEFAULT_GOAL := help

help:
	@echo "Common targets:"
	@echo "  make install          pip install runtime + benchmark requirements"
	@echo "  make benchmark        HF datasets + lm-eval host parity + scored Broca architecture eval (Llama)"
	@echo "  make benchmark-quick  preset=quick, model=$(BENCHMARK_MODEL)"
	@echo "  make test             pytest"
	@echo ""
	@echo "Benchmark env overrides: BENCHMARK_PRESET BENCHMARK_MODEL BENCHMARK_DEVICE"
	@echo "  BENCHMARK_LIMIT=50    cap examples per task (testing only per lm-eval docs)"
	@echo "  HF_TOKEN=…            required for gated checkpoints (Meta Llama, etc.)"
	@echo "  BENCHMARK_MODEL=gpt2  ungated tiny LM; Broca architecture eval skipped (baseline-only)"
	@echo "  PRESET variants: quick (winogrande,piqa,arc_easy) | standard (+boolq,arc_challenge) | nlp (+hellaswag)"

install:
	$(PIP) install -r requirements.txt
	$(PIP) install -r requirements-benchmark.txt

benchmark-deps:
	$(PIP) install -q -r requirements.txt
	$(PIP) install -q -r requirements-benchmark.txt

benchmark: benchmark-deps
	BENCHMARK_MODEL=$(BENCHMARK_MODEL) $(PYTHON) -m asi_broca_core.benchmarks --preset $(BENCHMARK_PRESET)

benchmark-quick: benchmark-deps
	BENCHMARK_MODEL=$(BENCHMARK_MODEL) $(PYTHON) -m asi_broca_core.benchmarks --preset quick

test:
	pytest -q
