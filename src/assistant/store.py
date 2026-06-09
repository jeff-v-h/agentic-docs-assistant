"""Vector store abstraction.

Two interchangeable backends behind one interface:

- `SqliteStore` (default): chunks + embeddings in SQLite; cosine search with
  numpy. Zero extra dependencies and fully legible — you can read the math.
- `ChromaStore` (optional, `pip install '.[chroma]'`): a persistent Chroma
  collection. Same interface.

Embeddings are stored already L2-normalized, so cosine similarity is a dot
product.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import BaseModel


class Chunk(BaseModel):
    """One retrievable unit of a source document."""

    id: str
    source: str  # relative path, e.g. "docs/config.md"
    index: int  # position within the source doc
    text: str


class SearchResult(BaseModel):
    """A chunk returned by a search, with its similarity score in [0, 1]."""

    chunk: Chunk
    score: float


class VectorStore(Protocol):
    """Minimal store interface shared by every backend."""

    def reset(self) -> None: ...
    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...
    def search(self, query_embedding: np.ndarray, k: int) -> list[SearchResult]: ...
    def count(self) -> int: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows; leaves zero rows as zeros."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class SqliteStore:
    """SQLite + numpy cosine search. The default backend."""

    def __init__(self, store_path: Path) -> None:
        self.db_path = Path(store_path) / "chunks.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id        TEXT PRIMARY KEY,
                source    TEXT NOT NULL,
                idx       INTEGER NOT NULL,
                text      TEXT NOT NULL,
                embedding BLOB NOT NULL,
                dim       INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def reset(self) -> None:
        self._conn.execute("DELETE FROM chunks")
        self._conn.commit()

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        embeddings = _normalize(np.asarray(embeddings, dtype=np.float32))
        rows = [
            (c.id, c.source, c.index, c.text, embeddings[i].tobytes(), embeddings.shape[1])
            for i, c in enumerate(chunks)
        ]
        self._conn.executemany(
            "INSERT OR REPLACE INTO chunks (id, source, idx, text, embedding, dim) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()

    def _load_all(self) -> tuple[list[Chunk], np.ndarray]:
        cur = self._conn.execute("SELECT id, source, idx, text, embedding, dim FROM chunks")
        chunks: list[Chunk] = []
        vectors: list[np.ndarray] = []
        for cid, source, idx, text, emb, dim in cur.fetchall():
            chunks.append(Chunk(id=cid, source=source, index=idx, text=text))
            vectors.append(np.frombuffer(emb, dtype=np.float32, count=dim))
        matrix = np.vstack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)
        return chunks, matrix

    def search(self, query_embedding: np.ndarray, k: int) -> list[SearchResult]:
        chunks, matrix = self._load_all()
        if not chunks:
            return []
        q = _normalize(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1))[0]
        scores = matrix @ q  # cosine similarity (both sides normalized)
        order = np.argsort(-scores)[:k]
        return [
            SearchResult(chunk=chunks[i], score=float(scores[i])) for i in order
        ]

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])


class ChromaStore:
    """Persistent Chroma collection. Optional backend (`.[chroma]`)."""

    COLLECTION = "docs"

    def __init__(self, store_path: Path) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - exercised only when chroma chosen
            raise RuntimeError(
                "store_backend='chroma' requires the optional dependency: "
                "install with `uv sync --extra chroma`."
            ) from exc
        Path(store_path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(store_path))
        self._collection = self._client.get_or_create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        self._client.delete_collection(self.COLLECTION)
        self._collection = self._client.get_or_create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        embeddings = _normalize(np.asarray(embeddings, dtype=np.float32))
        self._collection.add(
            ids=[c.id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "idx": c.index} for c in chunks],
        )

    def search(self, query_embedding: np.ndarray, k: int) -> list[SearchResult]:
        if self.count() == 0:
            return []
        q = _normalize(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1))
        res = self._collection.query(query_embeddings=q.tolist(), n_results=k)
        out: list[SearchResult] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for cid, text, meta, dist in zip(ids, docs, metas, dists, strict=True):
            out.append(
                SearchResult(
                    chunk=Chunk(
                        id=cid, source=str(meta["source"]), index=int(meta["idx"]), text=text
                    ),
                    score=1.0 - float(dist),  # cosine distance -> similarity
                )
            )
        return out

    def count(self) -> int:
        return int(self._collection.count())


def build_store(settings) -> VectorStore:
    """Construct the configured backend."""
    if settings.store_backend == "chroma":
        return ChromaStore(settings.store_path)
    return SqliteStore(settings.store_path)
