.PHONY: build build-test run test test-host lint typecheck check clean

IMAGE_NAME := yubi-pms:submission
TEST_IMAGE_NAME := yubi-pms:test
SOURCE_DATE_EPOCH ?= 1735689600

build:
	docker buildx build --provenance=false --build-arg SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) --output type=docker,rewrite-timestamp=true -t $(IMAGE_NAME) .

build-test:
	docker buildx build --target test --provenance=false --build-arg SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) --output type=docker,rewrite-timestamp=true -t $(TEST_IMAGE_NAME) .

run: build
	docker run --rm --network none $(IMAGE_NAME)

test: build-test
	docker run --rm --network none $(TEST_IMAGE_NAME) -v

test-host:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

typecheck:
	uv run mypy src tests scripts

check: lint typecheck test-host

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache outputs checkpoints
