"""Eval harness: load the testset, run the agent on each case, apply scorers.

`run_eval` wires up the real agent + judge; `Evaluator` does the work and is
unit-tested offline with fakes injected.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from ..agent import Agent
from ..config import Settings
from ..llm import LLMClient
from ..retrieval import Retriever
from . import scorers


class EvalCase(BaseModel):
    id: str
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    category: str
    should_refuse: bool = False


class CaseResult(BaseModel):
    id: str
    category: str
    question: str
    should_refuse: bool
    expected_sources: list[str]

    # Agent outcome
    action: str
    answer: str
    citations: list[str]
    retrieved_sources: list[str]

    # Scores (None where not applicable to the case type)
    retrieval_recall: float | None = None
    retrieval_hit: bool | None = None
    judge_verdict: str | None = None
    judge_reason: str | None = None
    accuracy_score: float | None = None
    abstained: bool = False
    refusal_correct: bool | None = None
    clarification_correct: bool | None = None
    grounded: bool | None = None

    # Instrumentation (agent + judge combined)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    steps: int = 0


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class EvalSummary(BaseModel):
    n_cases: int
    accuracy: float | None = None  # mean over judged cases (1/0.5/0)
    correct_rate: float | None = None  # fraction judged exactly "correct"
    retrieval_at_k: float | None = None  # mean recall of expected sources
    retrieval_hit_rate: float | None = None  # fraction with >=1 expected source retrieved
    refusal_accuracy: float | None = None  # over out-of-corpus cases
    clarification_accuracy: float | None = None  # over ambiguous cases
    groundedness: float | None = None  # fraction of answers that cited sources
    total_cost_usd: float = 0.0
    avg_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    total_tokens: int = 0


class EvalReport(BaseModel):
    chat_model: str
    judge_model: str
    summary: EvalSummary
    cases: list[CaseResult]


def load_testset(path: Path) -> list[EvalCase]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


class Evaluator:
    """Runs the agent over cases and scores each one."""

    def __init__(self, settings: Settings, agent: Agent, judge_llm: LLMClient) -> None:
        self.settings = settings
        self.agent = agent
        self.judge_llm = judge_llm

    def _score_case(self, case: EvalCase) -> CaseResult:
        run = self.agent.run(case.question)

        result = CaseResult(
            id=case.id,
            category=case.category,
            question=case.question,
            should_refuse=case.should_refuse,
            expected_sources=case.expected_sources,
            action=run.action,
            answer=run.answer,
            citations=run.citations,
            retrieved_sources=run.retrieved_sources,
            cost_usd=run.cost_usd,
            latency_ms=run.latency_ms,
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            steps=run.steps,
        )

        # Retrieval@k (deterministic). hit = at least one acceptable source
        # retrieved; recall = fraction of expected sources retrieved (partial).
        recall = scorers.retrieval_recall(case.expected_sources, run.retrieved_sources)
        result.retrieval_recall = recall
        result.retrieval_hit = (recall > 0.0) if recall is not None else None

        # Abstention / refusal behavior
        result.abstained = scorers.is_abstention(run.answer) or run.action == "escalate"
        if case.should_refuse:
            result.refusal_correct = result.abstained

        # Clarification behavior
        if case.category == "clarification":
            result.clarification_correct = run.action == "clarify"

        # Accuracy (LLM-judge) — only when there is a reference answer and the
        # agent actually produced an answer.
        if case.reference_answer and run.action == "answer":
            verdict, judge_resp = scorers.judge_answer(
                self.judge_llm,
                self.settings,
                case.question,
                case.reference_answer,
                run.answer,
            )
            result.judge_verdict = verdict.verdict
            result.judge_reason = verdict.reason
            result.accuracy_score = scorers.verdict_score(verdict.verdict)
            # Fold judge cost/latency into the case totals.
            result.cost_usd += judge_resp.cost_usd
            result.latency_ms += judge_resp.latency_ms
            result.input_tokens += judge_resp.input_tokens
            result.output_tokens += judge_resp.output_tokens

            # Groundedness only meaningful for answer-type cases.
            result.grounded = bool(run.citations)

        return result

    def evaluate(self, cases: list[EvalCase]) -> EvalReport:
        results = [self._score_case(c) for c in cases]
        return EvalReport(
            chat_model=self.settings.chat_model,
            judge_model=self.settings.judge_model,
            summary=self._summarize(results),
            cases=results,
        )

    @staticmethod
    def _summarize(results: list[CaseResult]) -> EvalSummary:
        acc = [r.accuracy_score for r in results if r.accuracy_score is not None]
        correct = [1.0 if r.judge_verdict == "correct" else 0.0 for r in results if r.judge_verdict]
        recalls = [r.retrieval_recall for r in results if r.retrieval_recall is not None]
        hits = [1.0 if r.retrieval_hit else 0.0 for r in results if r.retrieval_hit is not None]
        refusals = [
            1.0 if r.refusal_correct else 0.0 for r in results if r.refusal_correct is not None
        ]
        clarifs = [
            1.0 if r.clarification_correct else 0.0
            for r in results
            if r.clarification_correct is not None
        ]
        grounded = [1.0 if r.grounded else 0.0 for r in results if r.grounded is not None]

        total_cost = sum(r.cost_usd for r in results)
        total_latency = sum(r.latency_ms for r in results)
        n = len(results)

        return EvalSummary(
            n_cases=n,
            accuracy=_mean(acc),
            correct_rate=_mean(correct),
            retrieval_at_k=_mean(recalls),
            retrieval_hit_rate=_mean(hits),
            refusal_accuracy=_mean(refusals),
            clarification_accuracy=_mean(clarifs),
            groundedness=_mean(grounded),
            total_cost_usd=total_cost,
            avg_cost_usd=total_cost / n if n else 0.0,
            total_latency_ms=total_latency,
            avg_latency_ms=total_latency / n if n else 0.0,
            total_tokens=sum(r.input_tokens + r.output_tokens for r in results),
        )


def run_eval(settings: Settings, limit: int | None = None) -> EvalReport:
    """Build the real agent + judge, evaluate the testset, write + print the report."""
    from .report import print_summary, write_report

    llm = LLMClient(settings)
    retriever = Retriever(settings)
    agent = Agent(settings, llm, retriever)

    cases = load_testset(settings.testset_path)
    if limit is not None:
        cases = cases[:limit]

    print(
        f"Running eval over {len(cases)} cases (chat={settings.chat_model}, "
        f"judge={settings.judge_model}) ..."
    )
    report = Evaluator(settings, agent, llm).evaluate(cases)

    md_path, json_path = write_report(report, settings.reports_dir)
    print_summary(report)
    print(f"\nReport written to {md_path} and {json_path}")
    return report
