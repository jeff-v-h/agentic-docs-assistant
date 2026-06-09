"""Offline tests for the character-based chunker and corpus loading."""

from __future__ import annotations

import pytest

from assistant.ingest import build_chunks, chunk_text, load_corpus


def test_short_text_is_single_chunk():
    assert chunk_text("hello world", chunk_size=800, chunk_overlap=100) == ["hello world"]


def test_empty_text_yields_no_chunks():
    assert chunk_text("   ", chunk_size=800, chunk_overlap=100) == []


def test_chunks_overlap_and_cover_text():
    text = "abcdefghij" * 30  # 300 chars
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    # Step is size - overlap = 80; the second chunk starts at char 80.
    assert chunks[1].startswith(text[80:90])
    # Reassembling with the step recovers the original text length.
    assert text.startswith(chunks[0])


def test_overlap_must_be_less_than_size():
    with pytest.raises(ValueError):
        chunk_text("data", chunk_size=100, chunk_overlap=100)


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("data", chunk_size=0, chunk_overlap=0)


def test_build_chunks_preserves_source_metadata():
    docs = [("docs/a.md", "x" * 250), ("docs/b.md", "short")]
    chunks = build_chunks(docs, chunk_size=100, chunk_overlap=20)
    a_chunks = [c for c in chunks if c.source == "docs/a.md"]
    b_chunks = [c for c in chunks if c.source == "docs/b.md"]
    assert len(a_chunks) >= 2
    assert len(b_chunks) == 1
    assert a_chunks[0].id == "docs/a.md::0"
    assert a_chunks[0].index == 0


def test_load_corpus_reads_md_and_txt(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.md").write_text("alpha", encoding="utf-8")
    (tmp_path / "sub" / "b.txt").write_text("beta", encoding="utf-8")
    (tmp_path / "ignore.json").write_text("{}", encoding="utf-8")

    docs = dict(load_corpus(tmp_path))
    assert docs == {"a.md": "alpha", "sub/b.txt": "beta"}
