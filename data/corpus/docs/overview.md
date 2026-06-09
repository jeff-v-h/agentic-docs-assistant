# Beacon Overview

Beacon is an internal documentation assistant. It ingests a team's markdown and
text docs, indexes them for semantic search, and answers questions with answers
grounded in — and cited back to — the source documents.

Beacon is designed for **internal knowledge bases**: engineering runbooks,
product specs, onboarding guides, and support playbooks. It is not a public
chatbot and does not browse the web; it only answers from the corpus it was
given.

## Core ideas

- **Grounded answers.** Every answer cites the source documents it relied on.
  If the corpus does not support an answer, Beacon says it does not know rather
  than guessing.
- **Agentic retrieval.** Beacon decides when to search, when to ask a
  clarifying question, and when to escalate to a human.
- **Source-agnostic ingestion.** Any folder of `.md` / `.txt` files can be the
  corpus; swapping corpora requires no code changes.

## How a question flows

1. A user asks a question.
2. Beacon retrieves the most relevant chunks from the indexed corpus.
3. Beacon composes an answer from those chunks and cites the sources.
4. If retrieval is weak or the question is ambiguous, Beacon clarifies or
   abstains.

See `docs/quickstart.md` to get started, `docs/config.md` for configuration,
and `docs/retrieval.md` for how indexing and search work.
