"""Corpus ingestion: load docs -> chunk -> embed -> persist to the vector store.

The `Embedder` interface wraps a local sentence-transformers model so the
embedding backend can be swapped without touching ingest/retrieval. Local
embeddings avoid a second vendor API key (Anthropic has no embeddings endpoint).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel

from .config import Settings
from .store import Chunk, VectorStore, build_store

CORPUS_GLOBS = ("**/*.md", "**/*.txt")


class Embedder:
    """Local sentence-transformers embedder. Loads the model lazily."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 matrix of L2-normalized embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vecs = self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping character windows.

    `chunk_overlap` chars are shared between consecutive chunks so a fact that
    straddles a boundary still appears whole in at least one chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break
    return chunks


def load_corpus(corpus_dir: Path) -> list[tuple[str, str]]:
    """Return [(relative_source_path, text)] for every doc under corpus_dir."""
    corpus_dir = Path(corpus_dir)
    paths: list[Path] = []
    for pattern in CORPUS_GLOBS:
        paths.extend(corpus_dir.glob(pattern))
    docs: list[tuple[str, str]] = []
    for path in sorted(set(paths)):
        source = path.relative_to(corpus_dir).as_posix()
        docs.append((source, path.read_text(encoding="utf-8")))
    return docs


def build_chunks(docs: list[tuple[str, str]], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk every doc, preserving source-path + index metadata for citations."""
    chunks: list[Chunk] = []
    for source, text in docs:
        for i, piece in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
            chunks.append(Chunk(id=f"{source}::{i}", source=source, index=i, text=piece))
    return chunks


class IngestStats(BaseModel):
    docs: int
    chunks: int
    backend: str


def run_ingest(
    settings: Settings,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
) -> IngestStats:
    """(Re)build the vector store from the corpus. Local-only — no API key."""
    embedder = embedder or Embedder(settings.embedding_model)
    store = store or build_store(settings)

    docs = load_corpus(settings.corpus_dir)
    if not docs:
        raise RuntimeError(f"No documents found under {settings.corpus_dir}")

    chunks = build_chunks(docs, settings.chunk_size, settings.chunk_overlap)
    embeddings = embedder.embed([c.text for c in chunks])

    store.reset()
    store.add(chunks, embeddings)

    return IngestStats(docs=len(docs), chunks=len(chunks), backend=settings.store_backend)
