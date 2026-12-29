# Development, test and release tasks. `make` lists them.
#
# Local targets use .venv when there is one (`make install` creates it) and
# python3 otherwise. The docker ones need only docker with BuildKit.

SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# Extras `make install` adds: `test` needs no torch, `dev` has the local model.
EXTRAS ?= test
# Passed on to pytest by the local test targets, e.g. PYTEST_ARGS="-x -k recall".
PYTEST_ARGS ?=
# What test-hermetic runs: all, unit or functional.
SUITE ?= all
# Where to upload: pypi, testpypi, or a section of ~/.pypirc.
REPOSITORY ?= pypi

export IMAGE ?= ai-houkai-functional
RELEASE_IMAGE ?= ai-houkai-release

VERSION = $(shell sed -n 's/^version *= *"\(.*\)"/\1/p' pyproject.toml)

RELEASE_BUILD = docker build -f scripts/release.Dockerfile

# A token in the environment goes in by name, so that it shows up neither in the
# command line nor in an image; without one, ~/.pypirc is mounted read-only.
DOCKER_CREDENTIALS = $(if $(TWINE_PASSWORD),-e TWINE_USERNAME="$${TWINE_USERNAME:-__token__}" -e TWINE_PASSWORD,-v "$(HOME)/.pypirc:/tmp/.pypirc:ro")

.PHONY: help install test test-unit test-model test-functional test-hermetic \
	build build-docker publish publish-docker release-guard \
	clean clean-docker distclean

help: ## List the targets
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Create .venv with the package (editable), EXTRAS=test|dev, and the build tools
	test -x .venv/bin/python || python3 -m venv .venv
	.venv/bin/python -m pip install -e ".[$(EXTRAS)]" build twine

test: test-unit ## Same as test-unit

test-unit: ## Fast unit suite: no torch, no model download
	$(PYTHON) -m pytest -q tests -m "not needs_model" $(PYTEST_ARGS)

test-model: ## Unit tests that need the real embedding model (EXTRAS=dev)
	@$(require_model)
	$(PYTHON) -m pytest -q tests -m needs_model $(PYTEST_ARGS)

test-functional: ## Black-box tests of the installed commands (EXTRAS=dev)
	@$(require_model)
	PATH="$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("scripts"))'):$$PATH" \
		$(PYTHON) -m pytest -v functional_tests $(PYTEST_ARGS)

test-hermetic: ## Suites in docker with no network, SUITE=all|unit|functional
	./functional_tests/run.sh $(SUITE)

build: ## Build the wheel and sdist into dist/ and check them
	rm -rf build dist ai_houkai.egg-info
	$(PYTHON) -m build
	$(PYTHON) -m twine check --strict dist/*

build-docker: ## Same as build, in docker, with no network for the build itself
	rm -rf dist
	$(RELEASE_BUILD) --target dist --output type=local,dest=dist .

publish: release-guard ## Build and upload to REPOSITORY=pypi|testpypi
	$(MAKE) build
	@$(confirm_upload)
	$(PYTHON) -m twine upload --repository "$(REPOSITORY)" dist/*

publish-docker: release-guard ## Same as publish, built and uploaded in docker
	@test -n "$$TWINE_PASSWORD" || test -f "$(HOME)/.pypirc" || { \
		echo "error: set TWINE_PASSWORD to an API token, or create ~/.pypirc" >&2; exit 1; }
	$(MAKE) build-docker
	$(RELEASE_BUILD) --target tools -t $(RELEASE_IMAGE) .
	@$(confirm_upload)
	docker run --rm --user "$$(id -u):$$(id -g)" -e HOME=/tmp $(DOCKER_CREDENTIALS) \
		-v "$(CURDIR)/dist:/dist:ro" $(RELEASE_IMAGE) \
		sh -c 'twine upload --non-interactive --repository "$$1" /dist/*' sh "$(REPOSITORY)"

release-guard:
	@test -n "$(ALLOW_DIRTY)" || test -z "$$(git status --porcelain)" || { \
		echo "error: uncommitted changes would be released; commit them or set ALLOW_DIRTY=1" >&2; \
		exit 1; }

# Only fixed names inside the checkout: no variable can point these elsewhere.
clean: ## Remove build output and caches; memory stores and .venv stay
	rm -rf build dist ai_houkai.egg-info .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml
	find ai_houkai tests functional_tests examples scripts -name '*.pyc' -delete

clean-docker: ## Remove the docker images these targets build
	docker image rm -f $(IMAGE) $(RELEASE_IMAGE)

distclean: clean clean-docker ## clean, clean-docker, and remove .venv
	rm -rf .venv

define require_model
$(PYTHON) -c "import sentence_transformers" 2>/dev/null || { \
	echo "error: needs the local model: make install EXTRAS=dev, or use make test-hermetic" >&2; \
	exit 1; }
endef

# PyPI never accepts the same version twice, not even after deleting it.
define confirm_upload
test -n "$(YES)" || { \
	read -r -p "Upload ai-houkai $(VERSION) to $(REPOSITORY)? This cannot be undone. [y/N] " answer; \
	[[ "$$answer" == [yY] ]] || { echo "not uploaded" >&2; exit 1; }; }
endef
