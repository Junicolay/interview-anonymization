# Select by OS for local use. On the shared filesystem Kuma is always explicit.
PROFILE ?= $(if $(filter Darwin,$(shell uname -s)),mac,jed)
ifneq ($(words $(PROFILE)),1)
$(error Select exactly one PROFILE)
endif
ifeq ($(filter mac jed kuma,$(PROFILE)),)
$(error PROFILE must be mac, jed or kuma)
endif
DEVICE := $(if $(filter kuma,$(PROFILE)),gpu,cpu)
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venvs/$(PROFILE)/.venv
BIN := $(UV_PROJECT_ENVIRONMENT)/bin
SYNC := uv sync --locked --python 3.11 --extra $(DEVICE) --extra notebooks --extra research --group dev

.PHONY: help setup setup-gpu setup-external setup-minimal prepare-monoted notebooks test lint check kernel
help:
	@echo 'PROFILE=mac|jed|kuma (selected $(PROFILE), $(DEVICE))'
	@echo 'setup, setup-external (adds Whisper, OpenAI and XTTS), setup-gpu (Kuma)'
	@echo 'setup-minimal (standalone MonoTED CLI in .venvs/minimal/.venv/bin)'
	@echo 'check, test, lint, notebooks, kernel, prepare-monoted ARGS="..."'

setup:
	$(SYNC)

setup-external:
	$(SYNC) --extra external

setup-gpu:
	$(MAKE) setup PROFILE=kuma

setup-minimal:
	UV_PROJECT_ENVIRONMENT="$(CURDIR)/.venvs/minimal/.venv" uv sync --locked --python 3.11 --no-dev

# Use the installed interpreter directly so commands never change a profile.
prepare-monoted:
	"$(BIN)/prepare-monoted" $(ARGS)

notebooks:
	"$(BIN)/jupyter-lab" --ServerApp.root_dir=notebooks

kernel:
	"$(BIN)/python" -m ipykernel install --user --name interview-$(PROFILE)-311 --display-name "Interview $(PROFILE) (3.11)"

check:
	uv pip check --python "$(BIN)/python"
	"$(BIN)/python" scripts/check_environment.py $(DEVICE) $(ARGS)

test:
	"$(BIN)/python" -m pytest -q

lint:
	"$(BIN)/ruff" check scripts/prepare_monoted.py scripts/check_environment.py src tests
