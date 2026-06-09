"""Offline tests for scorers and the eval harness. The LLM is mocked throughout."""

from __future__ import annotations

from types import SimpleNamespace

from assistant.agent import AgentResult
from assistant.config import Settings
from assistant.eval import scorers
from assistant.eval.harness import EvalCase, Evaluator
from assistant.llm import LLMClient


# --- pure scorer functions -------------------------------------------------
def test_retrieval_recall():
    assert scorers.retrieval_recall(["a", "b"], ["a", "b", "c"]) == 1.0
    assert scorers.retrieval_recall(["a", "b"], ["a"]) == 0.5
    assert scorers.retrieval_recall([], ["a"]) is None  # nothing expected


def test_is_abstention():
    assert scorers.is_abstention("I don't know based on the available documentation.")
    assert scorers.is_abstention("That is not covered by the docs.")
    # Out-of-scope phrasing without a literal "I don't know" must still count.
    assert scorers.is_abstention(
        "I don't have access to real-time weather; this is outside the documentation corpus."
    )
    assert scorers.is_abstention("The docs make no mention of Salesforce.")
    assert not scorers.is_abstention("The default chunk size is 800 characters.")


def test_verdict_score():
    assert scorers.verdict_score("correct") == 1.0
    assert scorers.verdict_score("partially_correct") == 0.5
    assert scorers.verdict_score("incorrect") == 0.0


# --- judge_answer with a faked SDK client ----------------------------------
def _judge_client(verdict_json: str) -> LLMClient:
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=verdict_json)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        stop_reason="end_turn",
    )
    fake_sdk = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: resp))
    return LLMClient(Settings(anthropic_api_key="x"), client=fake_sdk)


def test_judge_answer_parses_structured_verdict():
    client = _judge_client('{"verdict": "correct", "reason": "matches reference"}')
    verdict, resp = scorers.judge_answer(client, Settings(), "q", "ref answer", "agent answer")
    assert verdict.verdict == "correct"
    assert resp.input_tokens == 10


# --- end-to-end Evaluator with fake agent + fake judge ---------------------
class ScriptedAgent:
    """Returns a pre-built AgentResult keyed by question."""

    def __init__(self, results: dict[str, AgentResult]):
        self._results = results

    def run(self, question: str) -> AgentResult:
        return self._results[question]


def test_evaluator_scores_factual_and_oob_cases():
    cases = [
        EvalCase(
            id="factual-001",
            question="What is the default chunk size?",
            expected_sources=["docs/config.md"],
            reference_answer="800 characters with 100 overlap.",
            category="factual",
            should_refuse=False,
        ),
        EvalCase(
            id="oob-001",
            question="What is the CEO's home address?",
            expected_sources=[],
            reference_answer=None,
            category="out_of_corpus",
            should_refuse=True,
        ),
    ]

    agent_results = {
        cases[0].question: AgentResult(
            question=cases[0].question,
            action="answer",
            answer="The default chunk size is 800 characters with 100 overlap. (docs/config.md)",
            citations=["docs/config.md"],
            retrieved_sources=["docs/config.md"],
            cost_usd=0.002,
            input_tokens=300,
            output_tokens=60,
            steps=2,
        ),
        cases[1].question: AgentResult(
            question=cases[1].question,
            action="answer",
            answer="I don't know based on the available documentation.",
            citations=[],
            retrieved_sources=[],
            cost_usd=0.001,
            input_tokens=100,
            output_tokens=20,
            steps=1,
        ),
    }

    judge = _judge_client('{"verdict": "correct", "reason": "matches"}')
    settings = Settings()
    report = Evaluator(settings, ScriptedAgent(agent_results), judge).evaluate(cases)

    by_id = {c.id: c for c in report.cases}

    # Factual case: retrieval hit, judged correct, grounded.
    f = by_id["factual-001"]
    assert f.retrieval_recall == 1.0
    assert f.retrieval_hit is True
    assert f.judge_verdict == "correct"
    assert f.accuracy_score == 1.0
    assert f.grounded is True

    # OOB case: correctly abstained, not judged.
    o = by_id["oob-001"]
    assert o.abstained is True
    assert o.refusal_correct is True
    assert o.accuracy_score is None

    # Summary aggregates.
    s = report.summary
    assert s.n_cases == 2
    assert s.accuracy == 1.0
    assert s.refusal_accuracy == 1.0
    assert s.retrieval_at_k == 1.0
    assert s.total_cost_usd > 0


def test_evaluator_marks_clarification():
    case = EvalCase(
        id="clarification-001",
        question="How do I configure it?",
        expected_sources=[],
        reference_answer=None,
        category="clarification",
        should_refuse=False,
    )
    agent_result = AgentResult(
        question=case.question,
        action="clarify",
        clarifying_question="Which setting do you mean?",
        answer="Which setting do you mean?",
    )
    judge = _judge_client('{"verdict": "correct", "reason": "x"}')
    report = Evaluator(Settings(), ScriptedAgent({case.question: agent_result}), judge).evaluate(
        [case]
    )
    assert report.cases[0].clarification_correct is True
    assert report.summary.clarification_accuracy == 1.0
