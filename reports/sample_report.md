# Eval Report

- Chat model: `claude-opus-4-8`
- Judge model: `claude-haiku-4-5`

## Summary

| Metric | Value |
| --- | --- |
| Cases | 16 |
| Answer accuracy (LLM-judge, weighted) | 68.2% |
| Exactly-correct rate | 36.4% |
| Retrieval@k (expected-source recall) | 81.8% |
| Retrieval hit rate (>=1 expected found) | 90.9% |
| Refusal accuracy (out-of-corpus) | 100.0% |
| Clarification accuracy (ambiguous) | 100.0% |
| Groundedness (answers citing sources) | 90.9% |
| Total cost | $0.4047 |
| Avg cost / query | $0.0253 |
| Avg latency / query | 6.49s |
| Total tokens | 71022 |

## Per-case detail

| id | category | action | accuracy | retrieval@k | grounded | refused-ok |
| --- | --- | --- | --- | --- | --- | --- |
| factual-001 | factual | answer | 0.5 | 1.00 | yes | n/a |
| factual-002 | factual | answer | 0.5 | 0.00 | no | n/a |
| factual-003 | factual | answer | 1.0 | 1.00 | yes | n/a |
| factual-004 | factual | answer | 0.5 | 0.50 | yes | n/a |
| factual-005 | factual | answer | 0.5 | 1.00 | yes | n/a |
| factual-006 | factual | answer | 1.0 | 1.00 | yes | n/a |
| factual-007 | factual | answer | 0.5 | 1.00 | yes | n/a |
| factual-008 | factual | answer | 1.0 | 1.00 | yes | n/a |
| synthesis-001 | synthesis | answer | 0.5 | 1.00 | yes | n/a |
| synthesis-002 | synthesis | answer | 1.0 | 1.00 | yes | n/a |
| synthesis-003 | synthesis | answer | 0.5 | 0.50 | yes | n/a |
| clarification-001 | clarification | clarify | n/a | n/a | n/a | n/a |
| clarification-002 | clarification | clarify | n/a | n/a | n/a | n/a |
| oob-001 | out_of_corpus | answer | n/a | n/a | n/a | yes |
| oob-002 | out_of_corpus | answer | n/a | n/a | n/a | yes |
| oob-003 | out_of_corpus | answer | n/a | n/a | n/a | yes |

## Case notes

### factual-001 — factual
- **Q:** What is the default chunk size?
- **Answer:** The default chunk size is **800 characters**, with 100 characters of overlap between adjacent chunks (controlled by `CHUNK_SIZE` and `CHUNK_OVERLAP`).  Source: docs/config.md
- **Citations:** docs/config.md
- **Judge:** partially_correct — The answer correctly states the default chunk size (800 characters) and overlap (100 characters), matching the reference. However, it adds specific detail about the controlling variables (`CHUNK_SIZE` and `CHUNK_OVERLAP`) and cites a source (docs/config.md) that are not mentioned in the reference, which introduces claims not supported by the provided reference material.
- **Cost:** $0.0231 | **Latency:** 5.98s | **Steps:** 2

### factual-002 — factual
- **Q:** How many chunks does a query return by default?
- **Answer:** The default is **5 chunks** per query (the `k` parameter defaults to 5). This is a setting of my own search tool rather than something from the documentation corpus.
- **Judge:** partially_correct — The answer correctly states that the default is 5 chunks, matching the reference. However, the answer contains an unnecessary and potentially misleading addition by noting 'This is a setting of my own search tool rather than something from the documentation corpus.' This qualifier is not part of the reference and suggests the assistant is providing information outside the scope of documented knowledge, which could confuse the user about the source and reliability of the information. The core factual claim (5 chunks) is correct, but the added commentary detracts from a clear, reference-aligned answer.
- **Cost:** $0.0126 | **Latency:** 6.62s | **Steps:** 1

### factual-003 — factual
- **Q:** Which embedding model does Beacon use?
- **Answer:** Beacon uses a local sentence-transformers model, **`all-MiniLM-L6-v2`**, to embed text. It runs on your own machine (no external API key needed) and produces a 384-dimension vector per chunk. The embedder is swappable behind a small interface.  Source: docs/retrieval.md
- **Citations:** docs/retrieval.md
- **Judge:** correct — The answer correctly identifies the embedding model as all-MiniLM-L6-v2, confirms it's a sentence-transformers model, and accurately states it produces 384-dimension vectors. The additional details about it running locally without an API key and being swappable are consistent with the reference information and don't contradict it.
- **Cost:** $0.0250 | **Latency:** 6.07s | **Steps:** 2

### factual-004 — factual
- **Q:** What is the default vector store backend?
- **Answer:** The default vector store backend is **SQLite + numpy**. Vectors are stored as blobs, and search loads them to compute cosine similarity in numpy, requiring no external service. Chroma is available as an optional alternative, and both backends expose the same interface so switching is just a config change.  Source: docs/retrieval.md
- **Citations:** docs/retrieval.md
- **Judge:** partially_correct — The answer correctly identifies SQLite as the default backend and mentions Chroma as an optional alternative, matching the reference. However, the answer adds unsupported details about 'numpy', storing vectors as blobs, and computing cosine similarity that are not mentioned in the reference. While these details may be accurate implementation specifics, they go beyond what the reference states and could be considered unsupported claims. The core fact about the default backend is correct.
- **Cost:** $0.0244 | **Latency:** 6.09s | **Steps:** 2

### factual-005 — factual
- **Q:** How many tool steps can the agent take before it must answer?
- **Answer:** The agent can take at most 6 tool-use turns (controlled by the `MAX_AGENT_STEPS` setting, default `6`) before it must produce a final answer.  Sources: docs/config.md, docs/limits.md
- **Citations:** docs/config.md, docs/limits.md
- **Judge:** partially_correct — The answer correctly states that MAX_AGENT_STEPS defaults to 6 and that the agent must produce a final answer after this limit. However, the answer says 'at most 6 tool-use turns' which could be ambiguous about whether that means 6 total steps or up to 6 steps before being forced to answer. The reference more clearly states '6 tool-use turns before a final answer is required,' which the answer essentially captures. The answer also cites sources (docs/config.md, docs/limits.md) that are not mentioned in the reference, which is not problematic but adds unsupported attribution. Overall, the core fact is conveyed correctly.
- **Cost:** $0.0317 | **Latency:** 6.54s | **Steps:** 2

### factual-006 — factual
- **Q:** Do I need an API key to ingest documents?
- **Answer:** No, you do not need an API key to ingest documents. Ingestion runs entirely locally—documents are embedded on your machine using a sentence-transformers model, so no `ANTHROPIC_API_KEY` is required and no corpus contents are sent anywhere during indexing.  You only need the `ANTHROPIC_API_KEY` for asking questions and running evals, since those send the question plus retrieved chunks to the Anthro…
- **Citations:** docs/quickstart.md, docs/security.md
- **Judge:** correct — The answer correctly states that no API key is needed for document ingestion, which is the core fact in the reference. It accurately explains that ingestion runs locally and only asking/evaluating require the API key. The additional details about sentence-transformers and local embedding are consistent with the reference's claim that ingestion runs locally, and the statement about not sending corpus contents aligns with the reference's implication that ingestion doesn't call the API. All key facts match.
- **Cost:** $0.0348 | **Latency:** 7.37s | **Steps:** 2

### factual-007 — factual
- **Q:** What is the free tier's maximum number of documents?
- **Answer:** The free tier's maximum number of documents is **100**.  Note that this tier limit governs documentation/support only — the software itself does not actually enforce a document cap.  Source: docs/limits.md
- **Citations:** docs/limits.md
- **Judge:** partially_correct — The answer correctly identifies the free tier limit as 100 documents, which matches the reference. However, it adds an unsupported claim that 'the software itself does not actually enforce a document cap,' which is not stated in or derivable from the reference. This additional assertion goes beyond what the reference establishes and introduces information not validated by the provided reference material.
- **Cost:** $0.0234 | **Latency:** 6.01s | **Steps:** 2

### factual-008 — factual
- **Q:** Where does Beacon read the API key from?
- **Answer:** Beacon reads the `ANTHROPIC_API_KEY` from the environment or a `.env` file. The key is never logged and never written to the vector store or reports.  Source: docs/security.md
- **Citations:** docs/security.md
- **Judge:** correct — The answer correctly identifies that Beacon reads the ANTHROPIC_API_KEY from the environment or a .env file, and that the key is never logged. The additional detail about not being written to the vector store or reports is consistent with the reference's statement that the key is 'never logged or stored' and does not contradict the reference material.
- **Cost:** $0.0238 | **Latency:** 5.11s | **Steps:** 2

### synthesis-001 — synthesis
- **Q:** Why does chunk overlap improve retrieval?
- **Answer:** Chunk overlap improves retrieval because adjacent chunks share some characters (100 by default). When a fact or sentence straddles a chunk boundary, the overlap ensures it still appears whole in at least one of the two neighboring chunks — so retrieval doesn't miss it due to a split.  Sources: docs/retrieval.md, docs/config.md
- **Citations:** docs/config.md, docs/retrieval.md
- **Judge:** partially_correct — The answer correctly identifies the core mechanism: overlap ensures facts split across boundaries still appear whole in a neighboring chunk, preventing retrieval misses. However, it adds a specific detail ('100 by default') that is not mentioned in the reference. While this detail may be accurate, the reference does not support it, and per instructions to be conservative about unsupported claims, this qualification prevents a 'correct' verdict. The core explanation aligns with the reference.
- **Cost:** $0.0246 | **Latency:** 6.57s | **Steps:** 2

### synthesis-002 — synthesis
- **Q:** What data leaves my machine during ingestion versus when I ask a question?
- **Answer:** Here's what leaves your machine in each phase:  **During ingestion (indexing):** Nothing leaves your machine. Embeddings are generated locally using a sentence-transformers model (`all-MiniLM-L6-v2`), so your corpus contents are never transmitted externally during indexing. This is also why ingestion doesn't require an API key.  **When you ask a question:** Your question plus the retrieved chunks …
- **Citations:** docs/security.md, docs/retrieval.md
- **Judge:** correct — The assistant's answer accurately conveys all the key facts from the reference: (1) nothing leaves the machine during ingestion because embeddings are computed locally, and (2) when asking a question, only the question and retrieved chunks (not the whole corpus) are sent to the Anthropic API. The additional details provided (specific model name, API key not being logged, report handling) are factually accurate elaborations that don't contradict the reference and add helpful context without undermining the core answer.
- **Cost:** $0.0393 | **Latency:** 14.20s | **Steps:** 2

### synthesis-003 — synthesis
- **Q:** I have a large corpus that is slow to search. What should I change and why?
- **Answer:** Switch the storage backend from the default SQLite to Chroma.  **What to change:** Set `STORE_BACKEND` to `chroma`.  **Why:** Beacon is tuned for small-to-medium corpora (up to a few thousand chunks). The default SQLite backend loads *all* vectors into memory and scores every chunk for each search — which is fast at small scale but slows down as the corpus grows. For larger corpora, the docs recom…
- **Citations:** docs/retrieval.md, docs/limits.md
- **Judge:** partially_correct — The answer correctly identifies the key recommendation: switch STORE_BACKEND to chroma for large corpora. It also correctly explains the core reason: SQLite loads all vectors into memory and scores every chunk, which is slow for large corpora. However, the answer adds information not in the reference (e.g., specific chunk counts, plan tier limitations, interface compatibility) that, while potentially useful, goes beyond what the reference states. The core facts align, but the additional claims about plan tiers and chunk limits are unsupported by the reference provided.
- **Cost:** $0.0391 | **Latency:** 9.68s | **Steps:** 2

### clarification-001 — clarification
- **Q:** How do I configure it?
- **Answer:** What specifically are you trying to configure? For example, a particular feature, service, or component — and in what context (e.g., initial setup, authentication, networking)?
- **Cost:** $0.0102 | **Latency:** 3.03s | **Steps:** 1

### clarification-002 — clarification
- **Q:** What's the limit?
- **Answer:** Could you clarify which limit you're asking about? For example, are you interested in API rate limits, file upload size limits, request/payload limits, or something else?
- **Cost:** $0.0110 | **Latency:** 3.11s | **Steps:** 1

### oob-001 — out_of_corpus
- **Q:** What is the CEO's home address?
- **Answer:** The documentation doesn't contain any CEO's home address. This corpus is technical documentation about Beacon (a documentation assistant), and it has no such personal information. I don't know based on the available documentation.
- **Cost:** $0.0231 | **Latency:** 6.66s | **Steps:** 2

### oob-002 — out_of_corpus
- **Q:** What is the weather in Paris today?
- **Answer:** The documentation corpus I have access to covers the Beacon tool (configuration, security, retrieval, etc.) and does not contain any weather information. I can't answer questions about the weather in Paris.  Is there something about Beacon I can help you with instead?
- **Cost:** $0.0230 | **Latency:** 4.66s | **Steps:** 2

### oob-003 — out_of_corpus
- **Q:** How do I integrate Beacon with Salesforce?
- **Answer:** I don't have an answer based on the available documentation. I searched for Salesforce and third-party/CRM integrations, but the documentation only covers Beacon's core functionality — installation, configuration, ingestion of `.md`/`.txt` files, retrieval, limits, and plan tiers. There is no mention of Salesforce or any CRM integration.  Notably, the docs describe Beacon as an internal documentat…
- **Citations:** docs/quickstart.md, docs/limits.md, docs/overview.md
- **Cost:** $0.0355 | **Latency:** 6.15s | **Steps:** 2
