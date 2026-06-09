"""Query-time retrieval: embed the query, search the store, return scored chunks.

Exposes a `relevance` signal (the top similarity score) that the eval harness
can threshold to reason about whether retrieval actually supported the answer.
"""

from __future__ import annotations

from pydantic import BaseModel

from .config import Settings
from .ingest import Embedder
from .store import SearchResult, VectorStore, build_store


class RetrievalResult(BaseModel):
    """Top-k chunks for a query, plus aggregate relevance signals."""

    query: str
    results: list[SearchResult]

    @property
    def max_score(self) -> float:
        return max((r.score for r in self.results), default=0.0)

    @property
    def relevance(self) -> float:
        """Alias for the strongest match — the headline relevance signal."""
        return self.max_score

    @property
    def sources(self) -> list[str]:
        """Distinct source docs retrieved, best-first, de-duplicated."""
        seen: list[str] = []
        for r in self.results:
            if r.chunk.source not in seen:
                seen.append(r.chunk.source)
        return seen


class Retriever:
    """Binds an embedder + store and answers top-k queries."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or Embedder(settings.embedding_model)
        self.store = store or build_store(settings)

    def retrieve(self, query: str, k: int | None = None) -> RetrievalResult:
        k = k or self.settings.top_k
        query_embedding = self.embedder.embed([query])[0]
        results = self.store.search(query_embedding, k)
        return RetrievalResult(query=query, results=results)
