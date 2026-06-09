"""Offline tests for the agent loop. The LLM and retriever are both faked."""

from __future__ import annotations

from assistant.agent import Agent
from assistant.config import Settings
from assistant.llm import LLMResponse, ToolUse
from assistant.retrieval import RetrievalResult
from assistant.store import Chunk, SearchResult


class FakeLLM:
    """Returns scripted LLMResponses in order, ignoring the request."""

    def __init__(self, responses: list[LLMResponse]):
        self._responses = list(responses)
        self.calls = 0

    def complete(self, *args, **kwargs) -> LLMResponse:
        self.calls += 1
        return self._responses.pop(0)


class FakeRetriever:
    def __init__(self, sources: list[str]):
        self._sources = sources

    def retrieve(self, query: str, k: int | None = None) -> RetrievalResult:
        results = [
            SearchResult(
                chunk=Chunk(id=f"{s}::0", source=s, index=0, text=f"text from {s}"),
                score=0.8,
            )
            for s in self._sources
        ]
        return RetrievalResult(query=query, results=results)


def _settings() -> Settings:
    return Settings(anthropic_api_key="x")


def test_agent_searches_then_answers_with_citation():
    responses = [
        LLMResponse(
            model="m",
            tool_uses=[ToolUse(id="t1", name="search_docs", input={"query": "chunk size"})],
            stop_reason="tool_use",
            raw_content=[{"type": "tool_use"}],
            input_tokens=100,
            output_tokens=20,
            cost_usd=0.001,
        ),
        LLMResponse(
            model="m",
            text="The default chunk size is 800 characters. Source: docs/config.md",
            stop_reason="end_turn",
            raw_content=[{"type": "text"}],
            input_tokens=200,
            output_tokens=40,
            cost_usd=0.002,
        ),
    ]
    agent = Agent(_settings(), FakeLLM(responses), FakeRetriever(["docs/config.md"]))

    result = agent.run("What is the default chunk size?")

    assert result.action == "answer"
    assert "800" in result.answer
    assert result.citations == ["docs/config.md"]
    assert result.retrieved_sources == ["docs/config.md"]
    assert result.steps == 2
    # Instrumentation accumulates across both calls.
    assert result.input_tokens == 300
    assert result.output_tokens == 60
    assert abs(result.cost_usd - 0.003) < 1e-9


def test_agent_returns_clarification():
    responses = [
        LLMResponse(
            model="m",
            tool_uses=[
                ToolUse(
                    id="t1",
                    name="ask_clarifying_question",
                    input={"question": "Which product version?"},
                )
            ],
            stop_reason="tool_use",
            raw_content=[{"type": "tool_use"}],
        )
    ]
    agent = Agent(_settings(), FakeLLM(responses), FakeRetriever([]))

    result = agent.run("How do I configure it?")

    assert result.action == "clarify"
    assert result.clarifying_question == "Which product version?"


def test_agent_escalates():
    responses = [
        LLMResponse(
            model="m",
            tool_uses=[ToolUse(id="t1", name="escalate", input={"reason": "needs a human"})],
            stop_reason="tool_use",
            raw_content=[{"type": "tool_use"}],
        )
    ]
    agent = Agent(_settings(), FakeLLM(responses), FakeRetriever([]))

    result = agent.run("Please reset my password")

    assert result.action == "escalate"
    assert "human" in result.answer


def test_agent_forces_answer_when_steps_exhausted():
    # Every step asks to search; the loop must stop and force a final answer.
    settings = Settings(anthropic_api_key="x", max_agent_steps=2)
    search_resp = LLMResponse(
        model="m",
        tool_uses=[ToolUse(id="t", name="search_docs", input={"query": "x"})],
        stop_reason="tool_use",
        raw_content=[{"type": "tool_use"}],
    )
    forced = LLMResponse(
        model="m",
        text="I don't know based on the available documentation.",
        stop_reason="end_turn",
        raw_content=[{"type": "text"}],
    )
    # 2 loop iterations (both search) + 1 forced final call.
    agent = Agent(
        settings, FakeLLM([search_resp, search_resp, forced]), FakeRetriever(["docs/a.md"])
    )

    result = agent.run("obscure question")

    assert result.action == "answer"
    assert "don't know" in result.answer
    assert result.steps == 2
