.PHONY: install ingest ask eval test lint format help

help:
	@echo "Targets:"
	@echo "  install  - create env and sync dependencies (uv)"
	@echo "  ingest   - (re)build the vector store from data/corpus/  [local embeddings, no API key]"
	@echo "  ask      - single-shot query: make ask Q=\"your question\"  [calls Claude — needs API key]"
	@echo "  eval     - run the eval harness over data/eval/testset.yaml [calls Claude — needs API key]"
	@echo "  test     - run pytest (mocks the LLM — no API key needed)"
	@echo "  lint     - ruff check"
	@echo "  format   - ruff format"

install:
	uv sync --extra chroma

ingest:
	uv run assistant ingest

# Usage: make ask Q="What is the default chunk size?"
ask:
	uv run assistant ask "$(Q)"

eval:
	uv run assistant eval

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .
