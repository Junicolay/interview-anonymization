.PHONY: help setup setup-minimal setup-gpu prepare-monoted notebooks test lint

help:
	@printf '%s\n' \
		' setup-minimal   Install dependencies for the MonoTED preparation script' \
		' setup           Install CPU, notebook, research, and development dependencies' \
		' setup-gpu       Install CUDA 12.1, notebook, and research dependencies' \
		' prepare-monoted Run the MonoTED preparation command (pass ARGS="...")' \
		' notebooks       Start JupyterLab with research dependencies' \
		' test            Run the project test suite' \
		' lint            Run Ruff checks'

setup-minimal:
	uv sync --locked --no-dev

setup:
	uv sync --locked --extra cpu --extra notebooks --extra research --group dev

setup-gpu:
	uv sync --locked --extra gpu --extra notebooks --extra research --group dev
	uv pip install --python .venv/bin/python "ipykernel>=6.29,<8" "jiwer>=3,<5" "pyarrow>=14,<25"

prepare-monoted:
	uv run --locked --no-dev prepare-monoted $(ARGS)

notebooks:
	uv run --locked --no-dev --extra cpu --extra notebooks --extra research jupyter lab --ServerApp.root_dir=notebooks

test:
	uv run --locked --extra cpu --extra notebooks --extra research --group dev pytest -q

lint:
	uv run --locked --extra cpu --extra notebooks --extra research --group dev ruff check scripts/prepare_monoted.py src tests
