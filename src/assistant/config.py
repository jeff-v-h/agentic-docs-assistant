"""Central configuration and the per-model price table.

All tunables live here so they are easy to find and swap. Settings are loaded
from the environment / a `.env` file via pydantic-settings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root: this file is src/assistant/config.py -> parents[2] is the repo root.
ROOT = Path(__file__).resolve().parents[2]


class ModelPrice(BaseModel):
    """USD price per 1,000,000 tokens."""

    input: float
    output: float


# Per-model pricing, USD per 1M tokens. Verified against Anthropic pricing at
# build time (2026-06). Update here when prices or model IDs change.
PRICES: dict[str, ModelPrice] = {
    "claude-opus-4-8": ModelPrice(input=5.00, output=25.00),
    "claude-sonnet-4-6": ModelPrice(input=3.00, output=15.00),
    "claude-haiku-4-5": ModelPrice(input=1.00, output=5.00),
}


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute request cost in USD from the price table.

    Returns 0.0 for unknown models (cost is informational, never load-bearing).
    """
    price = PRICES.get(model)
    if price is None:
        return 0.0
    return input_tokens / 1_000_000 * price.input + output_tokens / 1_000_000 * price.output


class Settings(BaseSettings):
    """Application settings. Override any field via env var or `.env`."""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Secrets
    anthropic_api_key: str | None = None

    # Models (current IDs verified at build time; brief's claude-opus-4-20250514
    # is stale). Opus 4.8 uses adaptive thinking — no temperature/budget_tokens.
    chat_model: str = "claude-opus-4-8"
    judge_model: str = "claude-haiku-4-5"

    # Embeddings — local sentence-transformers to avoid a second vendor key.
    embedding_approach: Literal["local"] = "local"
    embedding_model: str = "all-MiniLM-L6-v2"

    # Paths
    corpus_dir: Path = ROOT / "data" / "corpus"
    store_path: Path = ROOT / "data" / "store"
    reports_dir: Path = ROOT / "reports"
    testset_path: Path = ROOT / "data" / "eval" / "testset.yaml"

    # Vector store backend
    store_backend: Literal["sqlite", "chroma"] = "sqlite"

    # Chunking (characters)
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 5

    # Agent
    max_agent_steps: int = 6


def get_settings() -> Settings:
    """Construct a fresh Settings instance (reads env / .env each call)."""
    return Settings()
