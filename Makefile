
PYTHON ?= python
TEST_WORKERS ?= 2

.PHONY: test test-serial test-verbose format lint lint-check

test:
	$(PYTHON) -m tools.run_tests --workers $(TEST_WORKERS)

test-serial:
	$(PYTHON) -m tools.run_tests --workers 1

test-verbose:
	$(PYTHON) -m tools.run_tests --workers $(TEST_WORKERS) --verbose

format:
	ruff check --select I --fix .
	ruff format .

lint:
	ruff check --fix .
	ruff format .
	ruff check .

lint-check:
	ruff check .
	ruff format --check .
