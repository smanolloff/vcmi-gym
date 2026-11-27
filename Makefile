SHELL := /bin/bash -xeu
.SILENT:
.DEFAULT_GOAL = help

.PHONY: help _require-python-venv _ensure-pip-tools
.PHONY: create-venv
.PHONY: dependencies dependencies-update install
.PHONY: format lint test

help: ## Show this help
	echo "Tasks:"
	awk '/^[a-zA-Z][a-zA-Z0-9_.-]*:/ { \
		  target = $$0; sub(/:.*/, "", target); \
		  description = ""; \
		  if (match($$0, /##[[:space:]]*/)) \
		    description = substr($$0, RSTART + RLENGTH); \
		  printf "  \033[36m%-20s\033[0m %s\n", target, description; \
		}' $(MAKEFILE_LIST)

_require-python-venv:
	$(if $(or $(VIRTUAL_ENV),$(CONDA_PREFIX)),,\
		$(error Target must be run in a virtual environment))

_ensure-pip-tools:
	which pip-compile || pip install pip-tools

create-venv: ## Create a virtual environment
	python3.12 -m venv .venv

# XXX: VastAI containers should have those env vars set according to the image used.
# (e.g. image "vastai/pytorch:cuda-12.8.1-auto" will have PYTORCH_BACKEND=cu128)
# The CPU default is a fallback for local development.
PYTORCH_VERSION ?= 2.12.1
PYTORCH_BACKEND ?= cpu
TORCH = $(PYTORCH_VERSION)+$(PYTORCH_BACKEND)

pip-compile: _ensure-pip-tools
pip-compile: _require-python-venv
pip-compile:
	pip-compile \
		--strip-extras \
		--no-build-isolation \
		--pip-args="--only-binary=:all:" \
		--constraint=<(echo "torch==$(TORCH)") \
		--find-links="https://data.pyg.org/whl/torch-$(TORCH).html" \
		--output-file=requirements/requirements-torch-$(TORCH).txt \
		requirements/requirements.in

pip-install: _require-python-venv
pip-install:
	pip install -r requirements/requirements-torch-$(TORCH).txt

format: _require-python-venv ## Automatically reformat code and fix warnings if possible
	ruff format
	ruff check --fix

lint: _require-python-venv ## Check code for warnings
	ruff format --check
	ruff check
	basedpyright

build-connector:
	cd vcmi_gym/connectors/ \
	&& cmake --preset vcmigym-rel \
	&& cmake --build rel -- -j8 \
	&& cd ../../

build-connector-debug:
	cd vcmi_gym/connectors/ \
	&& cmake --preset vcmigym-build \
	&& cmake --build build -- -j8 \
	&& cd ../../

vastai-build-connector:
	cd vcmi_gym/connectors/ \
	&& cmake -S . -B rel -Wno-dev \
		-D CMAKE_BUILD_TYPE=Release \
		-D CMAKE_EXPORT_COMPILE_COMMANDS=0 \
	&& cmake --build rel/ -- -j$$(nproc)

vastai-rebuild:
	cd vcmi/ \
	&& cmake --build rel/ -- -j$$(nproc) \
	&& cd ../vcmi_gym/connectors \
	&& cmake --build rel/ -- -j$$(nproc)

# XXX: remove this once models trained on edges with typos are no longer used
# XXX: these commands work only with GNU sed
edge-typos:
	sed -i'' -e 's/"Global", "To", "Action"/"Global", "Has", "Action"/' \
		-e 's/"Unit", "Has", "Action"/"Unit", "By", "Action"/' \
		rl/v15/dual_vec_env.py

	sed -i'' -e 's/"<Global___Has___Action>": "<Global___To___Action>"/"<Global___To___Action>": "<Global___Has___Action>"/' \
		-e 's/"<Unit___By___Action>": "<Unit___Has___Action>"/"<Unit___Has___Action>": "<Unit___By___Action>"/' \
		rl/v15/{ppo,dna}_gnn.py

	cd vcmi
	sed -i'' -e '/EdgeType{/,/},/{/EDGE_GLOBAL_TO_ACTION/{n;s/"To"/"Has"/;};}' \
		-e '/EdgeType{/,/},/{/EDGE_UNIT_HAS_ACTION/{n;s/"Has"/"By"/;};}' \
		AI/MMAI/schema/v15/constants.h
	cmake --build rel -t MMAI/fast -- -j8
	cd ..
	$(MAKE) vastai-build-connector
