.PHONY: build run test lint typecheck check clean

IMAGE_NAME := yubi-pms:submission

build:
	docker build -t $(IMAGE_NAME) .

run:
	docker run --rm $(IMAGE_NAME)

test:
	uv run pytest -v

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy src tests

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache outputs checkpoints
