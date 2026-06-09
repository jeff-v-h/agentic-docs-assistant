# Beacon Retrieval & Indexing

Beacon turns documents into searchable vectors and finds the most relevant
chunks for each question.

## Embeddings

Beacon uses a **local sentence-transformers model (`all-MiniLM-L6-v2`)** to
embed text. Embeddings run on your own machine, so indexing the corpus needs no
external API key. The model produces a 384-dimension vector per chunk.

Anthropic does not offer a first-party embeddings endpoint, so a local model is
the default; the embedder is swappable behind a small interface.

## Similarity search

Chunk vectors are L2-normalized, so cosine similarity reduces to a dot product.
For each query, Beacon embeds the query, scores it against every stored chunk,
and returns the `TOP_K` highest-scoring chunks (default 5, see
`docs/config.md`).

The strongest score is exposed as a **relevance signal**. A low top score means
the corpus probably does not contain the answer — which is when Beacon should
abstain rather than answer.

## Storage backends

- **SQLite + numpy** (default): vectors stored as blobs; search loads them and
  computes cosine similarity in numpy. No external service.
- **Chroma** (optional): a persistent Chroma collection using cosine space.

Both expose the same interface, so switching backends is a config change.

## Why chunk overlap matters

Because chunks overlap (see chunking in `docs/config.md`), a sentence split
across a boundary still appears whole in one of the two neighboring chunks, so
retrieval does not miss it.
