"""Scorers applied to each eval case.

- Retrieval@k: deterministic — did the expected source doc(s) get retrieved?
- Accuracy: LLM-as-judge — a cheaper model grades the answer vs. the reference
  and returns a structured, pydantic-validated verdict.
- Abstention/hallucination: heuristic detection of "I don't know" behavior.
- Groundedness: did the answer cite sources?
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from ..config import Settings
from ..llm import LLMClient, LLMResponse
from ..prompts import JUDGE_SYSTEM_PROMPT, format_judge_input

# Phrases that signal the assistant declined to answer from the corpus.
# Kept broad on purpose: only consumed for out-of-corpus cases, so a false
# positive cannot inflate answer-accuracy — but a false negative would wrongly
# flag a correct abstention (as happened with a "weather is outside the docs"
# style refusal).
_ABSTENTION_MARKERS = (
    "i don't know",
    "i do not know",
    "don't know based",
    "do not know based",
    "cannot find",
    "couldn't find",
    "could not find",
    "no information",
    "not in the documentation",
    "not covered",
    "not available in",
    "documentation does not",
    "doesn't contain",
    "does not contain",
    "unable to find",
    "isn't in the documentation",
    "no relevant",
    # Out-of-scope / no-access phrasings (the agent may decline without searching)
    "i don't have access",
    "i do not have access",
    "outside the documentation",
    "outside the corpus",
    "outside the scope",
    "can only answer",
    "cannot answer",
    "can't answer",
    "no mention",
    "does not mention",
    "doesn't mention",
    "not something i can",
)


def retrieval_recall(expected_sources: list[str], retrieved_sources: list[str]) -> float | None:
    """Fraction of expected sources that were retrieved. None if no expectation."""
    if not expected_sources:
        return None
    hits = sum(1 for s in expected_sources if s in retrieved_sources)
    return hits / len(expected_sources)


def is_abstention(text: str) -> bool:
    """True if the answer text reads as a refusal / 'I don't know'."""
    lowered = text.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


VerdictLabel = Literal["correct", "partially_correct", "incorrect"]


class JudgeVerdict(BaseModel):
    verdict: VerdictLabel
    reason: str


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["correct", "partially_correct", "incorrect"],
        },
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}

_VERDICT_SCORE: dict[str, float] = {
    "correct": 1.0,
    "partially_correct": 0.5,
    "incorrect": 0.0,
}


def verdict_score(verdict: VerdictLabel) -> float:
    return _VERDICT_SCORE[verdict]


def judge_answer(
    judge_llm: LLMClient,
    settings: Settings,
    question: str,
    reference: str,
    answer: str,
) -> tuple[JudgeVerdict, LLMResponse]:
    """Grade an answer against a reference via the LLM judge (structured output)."""
    resp = judge_llm.complete(
        messages=[{"role": "user", "content": format_judge_input(question, reference, answer)}],
        system=JUDGE_SYSTEM_PROMPT,
        model=settings.judge_model,
        json_schema=JUDGE_SCHEMA,
        max_tokens=512,
    )
    verdict = JudgeVerdict.model_validate_json(resp.text)
    return verdict, resp
