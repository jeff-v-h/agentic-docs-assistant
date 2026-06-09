# Beacon Security & Data Handling

## API keys

Beacon reads `ANTHROPIC_API_KEY` from the environment or a `.env` file. The key
is never logged and never written to the vector store or reports. Do not commit
`.env`; it is git-ignored by default.

## What leaves your machine

- **Ingestion / embeddings:** stay local. The sentence-transformers model runs
  on your machine, so corpus contents are not sent anywhere during indexing.
- **Asking / evaluating:** the question plus the retrieved chunks are sent to
  the Anthropic API to compose an answer. Only the retrieved chunks — not the
  whole corpus — are transmitted.

## Data retention

Beacon stores embeddings and chunk text locally in the vector store. Delete the
store directory to remove all indexed data. Reports written to `reports/` may
contain question text and answer snippets; treat them as you would the corpus.

## Access control

Beacon has no built-in user accounts or per-document permissions. Anyone who can
run the CLI can query the entire indexed corpus. For multi-tenant use, run a
separate corpus and store per tenant.

## Refusal behavior

When retrieval does not support an answer, Beacon abstains and says it does not
know. This is a safety feature: it prevents fabricated answers about topics
outside the corpus.
