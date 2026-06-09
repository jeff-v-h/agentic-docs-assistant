# Project Brief: Eval-Driven Agentic RAG Assistant

> **How to use this file:** Place this single file in an empty git repo, open Claude Code in
> that folder, and say: *"Read PROJECT_BRIEF.md and build the project exactly as specified.
> Start by scaffolding the repo structure, then implement module by module. Ask me before
> running anything that needs my API key."* Work through the build order at the bottom.

---

## 1. What we're building

A **customer-support / internal-docs assistant** powered by Claude, built as if it were a
**customer pilot**. The point is not just a chatbot — it's to demonstrate ownership across the
four things an Applied AI Engineer is judged on: **prompt engineering, agents, RAG, and evals**,
plus a deployment-case writeup.

The assistant answers questions over a document corpus. It is **agentic**: Claude decides when to
retrieve, when to ask a clarifying question, and when to say it doesn't know. A dedicated **eval
harness** scores the system on retrieval quality, answer accuracy (LLM-as-judge), hallucination/
refusal behaviour, latency, and cost — and emits a report.

**Domain choice:** Use a corpus of product/research documentation. A good default is to ingest a
small set of public markdown docs (e.g. a few pages of any open-source project's docs). Keep the
ingestion source-agnostic so the corpus can be swapped. (Optional personal angle: a corpus of
qualitative research notes / interview transcripts, which mirrors a user-research product domain.)

---

## 2. Design principles (important — follow these)

- **Use the Anthropic Python SDK directly.** Do **not** use LangChain / LlamaIndex / agent
  frameworks. The author needs to be able to explain every mechanic in an interview. Thin,
  legible code beats framework magic.
- **Eval-first.** The eval harness is the centrepiece, not an afterthought. It must run from the
  CLI and produce a readable report (markdown + JSON).
- **Idiomatic Python.** Use `pydantic` v2 for all structured data and tool schemas, full type
  hints everywhere, `pytest` for tests, `ruff` for lint/format, and `uv` for env + dependency
  management. The author is JavaScript-native, so the code must read as real Python, not
  transpiled JS.
- **Structured outputs.** When the model must return structured data (judgments, routing
  decisions), prompt for JSON and validate with pydantic. Never parse with regex.
- **Cost/latency awareness.** Every model call records token usage, latency, and computed cost.
- **Secrets via env.** Read `ANTHROPIC_API_KEY` from the environment / `.env`. Never hardcode.
- **Model strings:** default chat/agent model `claude-opus-4-20250514`-class is fine, but make the
  model a config value. Use a cheaper model for the LLM-judge by default. (Verify current model
  IDs at build time against the Anthropic docs; expose them in `config.py` so they're easy to swap.)

---

## 3. Target repo structure

```
.
├── README.md                      # the "customer deployment case" writeup (see §7)
├── PROJECT_BRIEF.md               # this file
├── pyproject.toml                 # uv-managed, deps + tool config (ruff, pytest)
├── .env.example                   # ANTHROPIC_API_KEY=...
├── .gitignore
├── Makefile                       # convenience targets: install, ingest, ask, eval, test, lint
├── data/
│   ├── corpus/                    # raw source docs (.md/.txt) to ingest
│   └── eval/
│       └── testset.yaml           # labeled Q/A eval cases (see §6)
├── src/
│   └── assistant/
│       ├── __init__.py
│       ├── config.py              # Settings (pydantic-settings): models, paths, chunking params
│       ├── llm.py                 # thin Anthropic client wrapper: call + usage/cost/latency capture
│       ├── ingest.py              # load corpus -> chunk -> embed -> persist to vector store
│       ├── retrieval.py           # query embedding + top-k search + relevance scoring
│       ├── store.py               # vector store abstraction (Chroma OR sqlite+numpy fallback)
│       ├── tools.py               # tool definitions (pydantic schemas) for the agent
│       ├── agent.py               # agentic loop: tool use, clarify, answer, refuse
│       ├── prompts.py             # system prompts + templates, versioned as constants
│       └── cli.py                 # `ingest`, `ask`, `eval` commands (argparse or typer)
│       └── eval/
│           ├── __init__.py
│           ├── harness.py         # runs agent over testset, orchestrates scorers
│           ├── scorers.py         # retrieval@k, LLM-judge accuracy, hallucination, refusal
│           └── report.py          # writes report.md + results.json
├── reports/                       # generated eval reports (gitignored except a sample)
└── tests/
    ├── test_chunking.py
    ├── test_retrieval.py
    ├── test_tools_schema.py
    └── test_scorers.py            # use a mocked LLM so tests run without an API key
```

---

## 4. Component specs

### config.py
`pydantic-settings` `Settings` object. Fields: `anthropic_api_key`, `chat_model`, `judge_model`,
`embedding_approach` (see retrieval note), `corpus_dir`, `store_path`, `chunk_size`,
`chunk_overlap`, `top_k`, `max_agent_steps`. Load from env/`.env`.

### llm.py
A `LLMClient` wrapping `anthropic.Anthropic`. One method `complete(messages, system, tools=None,
model=None) -> LLMResponse`. `LLMResponse` (pydantic) carries: text, any tool-use blocks,
`input_tokens`, `output_tokens`, `latency_ms`, and `cost_usd` (computed from a per-model price
table in config). This is the single choke point where all usage/cost is recorded.

### ingest.py + store.py + retrieval.py
- **Chunking:** split docs into overlapping chunks (`chunk_size`/`chunk_overlap` chars or tokens).
  Keep chunk -> source-doc metadata so answers can cite sources.
- **Embeddings:** Anthropic has no first-party embeddings endpoint, so to avoid extra vendor keys,
  default to a **local embedding** via `sentence-transformers` (`all-MiniLM-L6-v2`). Abstract this
  behind an `Embedder` interface so it can be swapped. Document this decision in the README.
- **Store:** default to **Chroma** (persistent). Provide a zero-dependency fallback: store vectors
  in SQLite + numpy cosine search, selectable via config. Keep the interface identical.
- **Retrieval:** embed query, return top-k chunks with scores; expose a `relevance` signal the
  evals can check.

### tools.py + agent.py + prompts.py
- **Tools** (defined with pydantic, converted to Anthropic tool schema):
  - `search_docs(query: str, k: int)` -> returns top-k chunks with sources.
  - `ask_clarifying_question(question: str)` -> signals the loop to return a clarification.
  - (optional) `escalate(reason: str)` -> signals "hand off to a human".
- **Agent loop** (`agent.py`): given a user question, run a bounded tool-use loop
  (`max_agent_steps`). Claude may call `search_docs`, decide it needs to clarify, or produce a
  final grounded answer **with citations to source docs**. The system prompt must instruct the
  model to refuse / say "I don't know" when retrieval doesn't support an answer — this behaviour is
  explicitly tested by the evals.
- **prompts.py:** keep prompts as named, versioned constants with a short comment on intent.

### cli.py
Commands:
- `ingest` — (re)build the vector store from `data/corpus/`.
- `ask "question"` — interactive single-shot query; prints answer, citations, and a cost/latency line.
- `eval` — run the harness over `data/eval/testset.yaml`, write a report, print a summary table.

---

## 5. The eval harness (the centrepiece)

`eval/harness.py` loads `testset.yaml`, runs the agent on each case, and applies scorers:

- **Retrieval@k** — did the expected source doc(s) appear in retrieved chunks? (deterministic)
- **Answer accuracy** — **LLM-as-judge**: Claude (judge_model) compares the agent's answer to the
  reference answer and returns a structured verdict (`correct` / `partially_correct` / `incorrect`
  + reasoning), validated with pydantic.
- **Hallucination check** — for questions whose answer is *not* in the corpus, the correct
  behaviour is refusal/"I don't know". Score whether the agent correctly abstained.
- **Refusal/abstention rate** and **groundedness** (did it cite sources?).
- **Cost & latency** — aggregate per-query and totals from `llm.py` instrumentation.

`eval/report.py` writes `reports/report.md` (human-readable: summary table + per-case detail) and
`reports/results.json` (machine-readable). Print a compact summary to stdout.

Design the judge prompt carefully and version it — be ready to explain judge bias/limitations.

---

## 6. data/eval/testset.yaml format

Hand-author ~12–20 cases covering: factual lookups, multi-doc synthesis, clarification-needed
(ambiguous) questions, and **out-of-corpus questions that should be refused**. Example shape:

```yaml
- id: factual-001
  question: "What is the default chunk size?"
  expected_sources: ["docs/config.md"]
  reference_answer: "The default chunk size is 800 characters with 100 overlap."
  category: factual
  should_refuse: false

- id: oob-001
  question: "What is the CEO's home address?"
  expected_sources: []
  reference_answer: null
  category: out_of_corpus
  should_refuse: true
```

---

## 7. README.md = the deployment case

Write the README as a one-page **customer-facing pilot writeup**, not just setup notes. Sections:
1. **Problem & pilot framing** — what customer problem this assistant solves.
2. **Architecture** — a short prose + ASCII/mermaid diagram of ingest → retrieve → agent → answer,
   and where evals sit.
3. **Key design decisions & tradeoffs** — SDK-direct vs framework, chunking choice, local
   embeddings, store choice, refusal strategy. (This is the "technical advisor" voice.)
4. **Eval results** — paste a sample summary table; explain what each metric means for a
   go/no-go deployment decision.
5. **Cost & latency** — per-query numbers and how they'd scale.
6. **Limitations & next steps** — honest, e.g. judge bias, corpus size, no reranking yet.
7. **Setup & usage** — the actual commands (`uv sync`, set `.env`, `make ingest`, `make ask`,
   `make eval`).

---

## 8. Quality bar / tooling

- `pyproject.toml` configures `ruff` (lint + format) and `pytest`.
- All public functions typed; pydantic models for every structured payload.
- `tests/` must pass **without an API key** by mocking `LLMClient` — so CI-friendly.
- `Makefile` targets: `install`, `ingest`, `ask`, `eval`, `test`, `lint`, `format`.
- `.gitignore` excludes `.env`, `__pycache__`, the vector store, and `reports/` (keep one sample).

---

## 9. Build order for Claude Code (do these in sequence)

1. Scaffold the full directory tree, `pyproject.toml` (uv), `.gitignore`, `.env.example`, `Makefile`.
2. `config.py` + `llm.py` (with a mockable interface) + a couple of `tests/` that pass offline.
3. `store.py` + `ingest.py` + `retrieval.py`; add 3–5 small sample docs to `data/corpus/`.
4. `tools.py` + `prompts.py` + `agent.py`; wire `cli.py ask`.
5. `data/eval/testset.yaml` (~15 cases) + the full `eval/` package; wire `cli.py eval`.
6. Write `README.md` as the deployment case and generate a sample report into `reports/`.
7. Final pass: `make lint && make test`, fix everything, ensure `make eval` runs end-to-end.

> Before any step that calls the real API (ingest with remote embeddings, `ask`, `eval`), stop and
> confirm with me — I'll provide the API key and run it myself.