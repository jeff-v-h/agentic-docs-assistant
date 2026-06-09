"""Offline tests for the store + retriever.

Uses a deterministic fake embedder so no model weights are downloaded and no
network/API key is needed.
"""

from __future__ import annotations

import numpy as np

from assistant.config import Settings
from assistant.retrieval import Retriever
from assistant.store import Chunk, SqliteStore


class FakeEmbedder:
    """Maps known texts to fixed vectors; everything else to a zero-ish vector."""

    def __init__(self, table: dict[str, list[float]]):
        self.table = table

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(
            [self.table.get(t, [0.01, 0.01, 0.01]) for t in texts], dtype=np.float32
        )


def _store(tmp_path):
    store = SqliteStore(tmp_path)
    chunks = [
        Chunk(id="docs/config.md::0", source="docs/config.md", index=0, text="chunk size 800"),
        Chunk(id="docs/security.md::0", source="docs/security.md", index=0, text="api key safety"),
        Chunk(id="docs/limits.md::0", source="docs/limits.md", index=0, text="rate limits"),
    ]
    embeddings = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    store.add(chunks, embeddings)
    return store


def test_sqlite_store_roundtrip_and_count(tmp_path):
    store = _store(tmp_path)
    assert store.count() == 3


def test_retriever_ranks_by_cosine_similarity(tmp_path):
    store = _store(tmp_path)
    embedder = FakeEmbedder({"how big is a chunk": [0.9, 0.1, 0.0]})
    retriever = Retriever(Settings(), embedder=embedder, store=store)

    result = retriever.retrieve("how big is a chunk", k=2)

    assert len(result.results) == 2
    # Query vector points mostly along axis 0 -> config chunk ranks first.
    assert result.results[0].chunk.source == "docs/config.md"
    # Scores are sorted descending.
    assert result.results[0].score >= result.results[1].score
    assert result.relevance == result.results[0].score
    assert result.sources[0] == "docs/config.md"


def test_search_on_empty_store_returns_nothing(tmp_path):
    store = SqliteStore(tmp_path)
    retriever = Retriever(Settings(), embedder=FakeEmbedder({}), store=store)
    result = retriever.retrieve("anything")
    assert result.results == []
    assert result.relevance == 0.0


def test_reset_clears_store(tmp_path):
    store = _store(tmp_path)
    store.reset()
    assert store.count() == 0
