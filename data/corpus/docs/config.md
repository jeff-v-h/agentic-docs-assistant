# Beacon Configuration

All Beacon settings are read from the environment (or a `.env` file). Defaults
are chosen to work well out of the box; override only what you need.

## Chunking

Documents are split into overlapping chunks before indexing. The **default
chunk size is 800 characters with 100 characters of overlap.** Overlap keeps a
fact that straddles a boundary intact in at least one chunk.

- `CHUNK_SIZE` — characters per chunk. Default: `800`.
- `CHUNK_OVERLAP` — characters shared between adjacent chunks. Default: `100`.

Smaller chunks improve retrieval precision but can fragment context; larger
chunks preserve context but dilute relevance scores.

## Retrieval

- `TOP_K` — number of chunks returned per query. Default: `5`.

## Models

- `CHAT_MODEL` — the model that runs the agent loop. Default:
  `claude-opus-4-8`.
- `JUDGE_MODEL` — the cheaper model used by the eval harness as an
  LLM-as-judge. Default: `claude-haiku-4-5`.

## Storage

- `STORE_BACKEND` — `sqlite` (default) or `chroma`. The SQLite backend stores
  vectors locally and needs no external service.

## Agent

- `MAX_AGENT_STEPS` — the maximum number of tool-use turns before Beacon must
  produce a final answer. Default: `6`.
