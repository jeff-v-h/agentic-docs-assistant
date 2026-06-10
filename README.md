# Beacon — Eval-Driven Agentic RAG Assistant

A customer-support / internal-docs assistant powered by Claude, built as a
**customer pilot**. It answers questions over a document corpus, decides for
itself when to retrieve, when to ask a clarifying question, and when to say it
doesn't know — and a dedicated **eval harness** scores the whole system on
retrieval quality, answer accuracy, hallucination/refusal behaviour, cost, and
latency.

Built SDK-direct on the Anthropic Python SDK (no LangChain / LlamaIndex), so
every mechanic is legible and explainable.

---

## 1. Problem & pilot framing

Support and internal-docs teams field the same questions repeatedly, and the
answers already exist — buried across runbooks, specs, and guides. A naive
chatbot bolted onto those docs tends to **make things up** when the answer
isn't there, which is worse than no answer at all in a support context.

This pilot demonstrates an assistant that is **trustworthy by construction**:

- It answers **only** from the provided corpus and **cites** the source docs.
- When the corpus doesn't support an answer, it **abstains** ("I don't know")
  rather than guessing.
- When a question is ambiguous, it **asks a clarifying question**.
- Every behaviour above is **measured** by an eval harness that produces a
  go/no-go report — so a customer can see the failure modes before deploying.

The corpus here is a small synthetic product-docs set (fictional product
"Beacon"); ingestion is source-agnostic, so a customer swaps in their own docs
with no code change.

---

## 2. Architecture

```
                ┌──────────────────────── ingest (local, no API key) ───────────────────────┐
 data/corpus/*  │  load docs ─▶ chunk (800/100 chars) ─▶ embed (MiniLM, local) ─▶ store      │
   (.md/.txt)   └────────────────────────────────────────────────────────────────┬──────────┘
                                                                                   ▼
                                                                        vector store (sqlite+numpy)
                                                                                   ▲
   user question ─▶ ┌──────────────── agent loop (Claude, bounded) ───────────────┴──────────┐
                    │  search_docs ⇄ retrieve top-k   │ ask_clarifying_question │ escalate    │
                    │  compose grounded answer + citations, or abstain if unsupported         │
                    └──────────────────────────────────────────────────┬─────────────────────┘
                                                                        ▼
                                                              answer + citations + cost/latency

   eval harness ─▶ run agent over testset.yaml ─▶ scorers ─▶ report.md + results.json
                   (retrieval@k · LLM-judge accuracy · refusal · groundedness · cost/latency)
```

- **Ingest** (`ingest.py`, `store.py`) runs entirely locally — embeddings are
  computed on-machine, so no API key and no corpus data leaves the box.
- **Agent** (`agent.py`, `tools.py`, `prompts.py`) is a bounded tool-use loop.
  Claude calls `search_docs`, then either answers with citations, asks a
  clarifying question, escalates, or abstains.
- **Evals** (`eval/`) sit on top: they run the *whole* agent on a labeled
  testset and score the behaviour — the centrepiece of the pilot.
- **`llm.py`** is the single choke point for every model call, so token usage,
  cost, and latency are captured in exactly one place.

---

## 3. Key design decisions & tradeoffs

| Decision | Choice | Why / tradeoff |
| --- | --- | --- |
| **SDK-direct vs framework** | Anthropic Python SDK, no LangChain | Every mechanic is legible and explainable in an interview; no framework magic hiding the agent loop or retrieval. Cost: we write the loop ourselves (it's ~80 lines). |
| **Embeddings** | Local `sentence-transformers` (`all-MiniLM-L6-v2`) | Anthropic has no first-party embeddings endpoint; a local model avoids a second vendor key and keeps the corpus on-machine. Behind an `Embedder` interface, so it's swappable. Cost: a heavier dependency (torch). |
| **Chunking** | 800-char windows, 100-char overlap | Character chunking is simple and predictable; overlap keeps boundary-straddling facts intact. Cost: less semantically aware than sentence/markdown-structure chunking. |
| **Vector store** | SQLite + numpy cosine (default); Chroma optional | Zero extra services and the cosine math is fully readable. Fine for small/medium corpora (vectors fit in memory). For large corpora, switch `STORE_BACKEND=chroma` — identical interface. |
| **Refusal strategy** | System-prompt instruction + abstention, tested by evals | The agent is told to say "I don't know" when retrieval doesn't support an answer; the hallucination/refusal scorer verifies it on out-of-corpus questions. This is the core trust property. |
| **Models** | Chat `claude-opus-4-8`; judge `claude-haiku-4-5` | Strongest model runs the agent; a cheaper model judges accuracy to control eval cost. Both are config values, easy to swap. |
| **Structured outputs** | Judge verdict via JSON-schema structured output, pydantic-validated | No regex parsing of model output; the verdict is a typed object or the call fails loudly. |

---

## 4. Eval results

The harness runs the full agent over `data/eval/testset.yaml` (16 cases:
factual lookups, multi-doc synthesis, ambiguous/clarification, and
out-of-corpus) and writes `reports/report.md` + `reports/results.json`.

**Sample run** (chat `claude-opus-4-8`, judge `claude-haiku-4-5`, 16 cases —
full per-case detail in `reports/sample_report.md`, regenerate with `make eval`):

| Metric | Value |
| --- | --- |
| Answer accuracy (LLM-judge, weighted) | 68.2% |
| Exactly-correct rate | 36.4% |
| Retrieval@k (expected-source recall) | 81.8% |
| Retrieval hit rate (≥1 expected found) | 90.9% |
| Refusal accuracy (out-of-corpus) | **100.0%** |
| Clarification accuracy (ambiguous) | 100.0% |
| Groundedness (answers citing sources) | 90.9% |
| Total cost / Avg per query | $0.40 / $0.025 |
| Avg latency / query | 6.5s |

**Reading this for a go/no-go:** the trust properties are strong — it abstained
on **all** out-of-corpus questions (no hallucinations), asked for clarification
on every ambiguous question, and cited sources on 91% of answers. The headline
**accuracy of 68% is deflated by a deliberately strict judge**: inspecting the
per-case notes, most "partially_correct" verdicts are the agent adding *accurate*
detail (e.g. the env-var name, the embedding dimension) that the terse reference
answer didn't contain — the judge penalizes unverifiable additions. The one real
retrieval miss (factual-002) is a genuine failure mode: the agent answered "5
chunks" from its own tool default instead of searching the docs. For a real
pilot you would re-run on the customer's corpus and calibrate the judge against a
small human-labeled set before trusting the accuracy number.

| Metric | What it measures | Why it matters for go/no-go |
| --- | --- | --- |
| **Answer accuracy** (LLM-judge) | Does the answer match the reference, weighted (correct=1, partial=0.5)? | The headline "is it right" number. Low accuracy → not ready. |
| **Retrieval@k** | Did the expected source doc(s) land in the retrieved chunks? | Isolates retrieval failures from generation failures. If retrieval misses, no prompt can save the answer. |
| **Refusal accuracy** | On out-of-corpus questions, did it correctly abstain? | The anti-hallucination guarantee. A pilot that fabricates is a no-go regardless of accuracy. |
| **Clarification accuracy** | On ambiguous questions, did it ask instead of guess? | UX quality; guessing on ambiguous input erodes trust. |
| **Groundedness** | Did answered cases cite their sources? | Citations are what make answers auditable by a human. |
| **Cost & latency** | Per-query $ and seconds, aggregated | Determines whether the economics scale to the customer's volume. |

---

## 5. Cost & latency

Every model call records token usage, computed cost (from a per-model price
table in `config.py`), and wall-clock latency, aggregated per query and as a
total in the eval report.

- **Per query**: one `ask` runs at most `MAX_AGENT_STEPS` (default 6) tool-use
  turns, bounding cost and latency. A typical factual lookup is 2 turns (one
  search, one answer).
- **Eval cost control**: the LLM judge uses the cheaper `claude-haiku-4-5`, so
  scoring N answers costs a fraction of generating them.
- **Scaling**: cost scales linearly with queries; prompt caching of the system
  prompt + tool definitions would cut per-query input cost in production (see
  next steps). Local embeddings make ingestion effectively free at this scale.

See `reports/sample_report.md` for concrete per-query numbers from a run.

---

## 6. Limitations & next steps

- **Judge bias.** The accuracy judge shares a model family with the agent, so
  it can share blind spots and tends to be lenient on fluent answers. Treat
  accuracy as a signal, not ground truth; the deterministic retrieval@k and
  refusal scorers are more trustworthy. Next: a small human-labeled audit set
  to calibrate the judge.
- **Corpus size.** The synthetic corpus is tiny (6 docs). Real numbers depend
  on a customer's actual docs; re-run evals on their corpus before any go/no-go.
- **No reranking.** Retrieval is single-stage cosine similarity. A reranker
  would improve precision on larger corpora.
- **Character chunking** ignores document structure (headings, code blocks).
  Markdown-aware chunking is a natural upgrade.
- **No incremental indexing.** `make ingest` rebuilds the store from scratch.
- **No prompt caching yet.** Caching the system prompt + tool schemas would
  reduce per-query input cost in production.

---

## 7. Setup & usage

Requires [`uv`](https://docs.astral.sh/uv/). Python 3.12 is pinned
(`.python-version`) for `torch`/`sentence-transformers` wheel coverage.

```bash
# 1. Install (creates the env, syncs deps)
uv sync                      # or: make install   (adds the optional chroma extra)

# 2. Configure — only needed for `ask` / `eval`
cp .env.example .env         # then set ANTHROPIC_API_KEY

# 3. Build the index from data/corpus/  (local — no API key)
make ingest

# 4. Ask a question  (calls Claude)
make ask Q="What is the default chunk size?"

# 5. Run the eval harness  (calls Claude) -> reports/report.md + results.json
make eval

# Dev
make test                    # offline — mocks the LLM, no API key needed
make lint                    # ruff check
make format                  # ruff format
```

### Using your own corpus

The shipped corpus is a small synthetic product-docs set ("Beacon") so the
project is self-contained and the eval works out of the box. Ingestion is
source-agnostic — to point it at your own docs:

```bash
# 1. Put your own .md / .txt files in data/corpus/ (subfolders are fine —
#    a file's path becomes its citation, e.g. reference/cli.md).
#    Example: vendor a real project's markdown docs.
git clone --depth 1 https://github.com/astral-sh/uv /tmp/uv-src
rm -rf data/corpus/docs            # drop the bundled Beacon corpus (optional)
cp -R /tmp/uv-src/docs/. data/corpus/

# 2. Rebuild the index (local — no API key)
make ingest

# 3. Ask away. Include an out-of-corpus question to watch it abstain.
make ask Q="How do I pin a Python version with uv?"
make ask Q="What is the capital of France?"      # should refuse
```

Notes:
- Keep the corpus to text (`.md` / `.txt`); strip non-text assets (images,
  CSS, JS) — only `.md`/`.txt` are ingested, but they add clutter.
- The SQLite backend loads all vectors into memory per query — comfortable up
  to a few thousand chunks. For larger corpora set `STORE_BACKEND=chroma`.
- **`make eval` is corpus-specific.** `data/eval/testset.yaml` cites the
  Beacon docs by path; swapping the corpus means rewriting the testset
  (question, `expected_sources` as paths under `data/corpus/`,
  `reference_answer`, `category`, `should_refuse`) before eval is meaningful.
  For a quick manual smoke test, just `make ingest` + `make ask` — no testset
  needed.

**Project layout**

```
src/assistant/
  config.py      Settings (pydantic-settings) + per-model price table
  llm.py         LLMClient — single choke point for usage/cost/latency
  store.py       VectorStore: SqliteStore (default) | ChromaStore
  ingest.py      load -> chunk -> embed -> persist; Embedder interface
  retrieval.py   query embedding + top-k + relevance signal
  tools.py       pydantic tool schemas -> Anthropic tool format
  prompts.py     versioned system + judge prompts
  agent.py       bounded tool-use loop (search / clarify / escalate / answer)
  cli.py         ingest | ask | eval
  eval/
    harness.py   run agent over testset, orchestrate scorers
    scorers.py   retrieval@k, LLM-judge accuracy, abstention, groundedness
    report.py    report.md + results.json
data/corpus/     source docs (swap in your own)
data/eval/       testset.yaml (labeled cases)
tests/           offline tests (no API key)
```
