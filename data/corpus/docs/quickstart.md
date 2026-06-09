# Beacon Quickstart

This guide takes you from an empty install to your first grounded answer.

## 1. Install

Beacon uses `uv` for environment and dependency management:

```
uv sync
```

## 2. Configure

Copy `.env.example` to `.env` and set your `ANTHROPIC_API_KEY`. Ingestion runs
locally and does **not** need the key; asking questions and running evals do.

## 3. Add documents

Drop any `.md` or `.txt` files into `data/corpus/`. Subfolders are fine — the
folder structure is preserved in citations.

## 4. Ingest

```
make ingest
```

This loads the corpus, splits it into chunks, embeds each chunk locally, and
writes the vectors to the store. Re-run it whenever the corpus changes.

## 5. Ask

```
make ask Q="What is the default chunk size?"
```

Beacon prints the answer, the source documents it cited, and a one-line
cost/latency summary for the request.

## 6. Evaluate

```
make eval
```

This runs the eval harness over the labeled test set and writes a report. See
`docs/retrieval.md` for what is being measured under the hood.
