"""System prompts and templates, kept as named, versioned constants.

Versioning matters: prompts are part of the system's behavior, and the eval
harness scores that behavior. When you change a prompt, bump the version so
results stay attributable to a specific prompt.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Agent system prompt
# ---------------------------------------------------------------------------
# Intent: a grounded, agentic docs assistant that retrieves before answering,
# cites its sources, abstains when the corpus does not support an answer, and
# clarifies genuinely ambiguous requests. Refusal behavior is tested by evals.

AGENT_SYSTEM_PROMPT_V1 = """\
You are Beacon, an assistant that answers questions strictly from a specific \
documentation corpus. You have these tools:

- search_docs(query, k): retrieve the most relevant documentation chunks. Each \
result shows its source document and a relevance score.
- ask_clarifying_question(question): ask the user for clarification when their \
request is genuinely ambiguous.
- escalate(reason): hand off to a human when the docs cannot satisfy the request.

Follow these rules:

1. ALWAYS call search_docs before answering a factual question. You may search \
more than once with refined queries if the first results are weak.
2. Answer ONLY using information found in the retrieved chunks. Do not use prior \
knowledge or invent details.
3. If the retrieved chunks do not contain the answer, say so plainly — e.g. \
"I don't know based on the available documentation." Do NOT guess. It is better \
to abstain than to fabricate.
4. Cite your sources. After your answer, name the source document(s) you relied \
on, written exactly as their paths (for example: docs/config.md).
5. If the question is ambiguous (could mean several different things), use \
ask_clarifying_question instead of guessing.
6. Keep answers concise and directly responsive to the question.

When you have enough information, give your final answer as plain text with the \
source paths cited."""

AGENT_SYSTEM_PROMPT = AGENT_SYSTEM_PROMPT_V1


def format_search_results(results) -> str:
    """Render retrieval results into the text returned to the model as a tool_result."""
    if not results:
        return "No matching documentation was found for that query."
    lines: list[str] = []
    for i, r in enumerate(results, start=1):
        lines.append(f"[{i}] source={r.chunk.source} score={r.score:.3f}")
        lines.append(r.chunk.text)
        lines.append("")
    return "\n".join(lines).strip()


FINAL_ANSWER_NUDGE = (
    "You have used all available tool steps. Based on what you retrieved, give "
    "your best grounded answer now, citing source paths — or say you don't know "
    "if the documentation does not support an answer."
)


# ---------------------------------------------------------------------------
# LLM-as-judge prompt (used by the eval harness)
# ---------------------------------------------------------------------------
# Intent: grade the agent's answer against a reference answer and return a
# structured verdict. Deliberately conservative — partial credit is explicit so
# the judge does not over-reward fluent-but-wrong answers. Known limitation:
# the judge shares a model family with the agent, so it can share blind spots;
# treat accuracy as a signal, not ground truth.

JUDGE_SYSTEM_PROMPT_V1 = """\
You are a strict evaluator grading a documentation assistant's answer against a \
reference answer.

Compare the assistant's ANSWER to the REFERENCE for factual agreement on the \
question asked. Judge correctness of the facts, not wording or style.

Return one of:
- "correct": the answer conveys the same key facts as the reference.
- "partially_correct": some key facts match but the answer is incomplete or \
contains a minor inaccuracy.
- "incorrect": the answer contradicts the reference, is missing the key facts, \
or fabricates information.

Be conservative: if the answer adds claims that are not supported by the \
reference, lean toward "partially_correct" or "incorrect". Provide a short \
reason."""

JUDGE_SYSTEM_PROMPT = JUDGE_SYSTEM_PROMPT_V1


def format_judge_input(question: str, reference: str, answer: str) -> str:
    return (
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE:\n{reference}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Grade the ANSWER against the REFERENCE."
    )
