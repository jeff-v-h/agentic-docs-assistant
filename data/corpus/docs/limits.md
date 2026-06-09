# Beacon Limits & Tiers

## Corpus size

Beacon is tuned for small-to-medium internal corpora (up to a few thousand
chunks). The default SQLite backend loads all vectors into memory for each
search, which is fast at this scale. For larger corpora, switch
`STORE_BACKEND` to `chroma`.

## Request limits

- A single `ask` runs at most `MAX_AGENT_STEPS` tool-use turns (default 6)
  before it must produce a final answer. This bounds latency and cost per
  question.
- There is no built-in rate limiting; the underlying Anthropic API rate limits
  still apply to your account.

## Plan tiers

| Tier   | Max documents | Backends         | Support       |
| ------ | ------------- | ---------------- | ------------- |
| Free   | 100           | sqlite           | community     |
| Team   | 5,000         | sqlite, chroma   | email         |
| Scale  | unlimited     | sqlite, chroma   | priority      |

Tiers govern documentation/support only; the software itself does not enforce a
document cap.

## Known limitations

- No reranking step after retrieval yet.
- No incremental indexing — `make ingest` rebuilds the store from scratch.
- Answers are only as good as the corpus; stale docs produce stale answers.
