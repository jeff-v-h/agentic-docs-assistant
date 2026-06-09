"""The agentic loop: search, clarify, answer, refuse — bounded by max_agent_steps.

Given a question, the agent runs a tool-use loop. Claude decides whether to
search, ask a clarifying question, escalate, or produce a final grounded answer
with citations. The loop is bounded; on the last step the agent is forced to
answer or abstain without further tool calls.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .config import Settings
from .llm import LLMClient, LLMResponse
from .prompts import AGENT_SYSTEM_PROMPT, FINAL_ANSWER_NUDGE, format_search_results
from .retrieval import Retriever
from .tools import (
    ASK_CLARIFYING_QUESTION,
    ESCALATE,
    INPUT_MODELS,
    SEARCH_DOCS,
    anthropic_tools,
)

Action = Literal["answer", "clarify", "escalate"]


class AgentResult(BaseModel):
    """The outcome of one agent run, with citations and instrumentation."""

    question: str
    action: Action = "answer"
    answer: str = ""
    clarifying_question: str | None = None
    citations: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)

    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class Agent:
    """Runs the bounded tool-use loop over the documentation corpus."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        retriever: Retriever,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.retriever = retriever

    def run(self, question: str) -> AgentResult:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        tools = anthropic_tools()

        result = AgentResult(question=question)
        retrieved: list[str] = []  # source docs seen across all searches (ordered, de-duped)

        for step in range(self.settings.max_agent_steps):
            resp = self.llm.complete(messages, system=AGENT_SYSTEM_PROMPT, tools=tools)
            result.steps = step + 1
            self._accumulate(result, resp)
            messages.append({"role": "assistant", "content": resp.raw_content})

            if not resp.wants_tools:
                return self._finalize(result, resp.text, retrieved)

            tool_results: list[dict[str, Any]] = []
            for tu in resp.tool_uses:
                if tu.name == ASK_CLARIFYING_QUESTION:
                    args = INPUT_MODELS[ASK_CLARIFYING_QUESTION](**tu.input)
                    result.action = "clarify"
                    result.clarifying_question = args.question
                    result.answer = args.question
                    result.retrieved_sources = retrieved
                    return result

                if tu.name == ESCALATE:
                    args = INPUT_MODELS[ESCALATE](**tu.input)
                    result.action = "escalate"
                    result.answer = args.reason
                    result.retrieved_sources = retrieved
                    return result

                if tu.name == SEARCH_DOCS:
                    args = INPUT_MODELS[SEARCH_DOCS](**tu.input)
                    retrieval = self.retriever.retrieve(args.query, k=args.k)
                    for source in retrieval.sources:
                        if source not in retrieved:
                            retrieved.append(source)
                    content = format_search_results(retrieval.results)
                else:  # unknown tool — return an error result so the model can recover
                    content = f"Unknown tool: {tu.name}"

                tool_results.append(
                    {"type": "tool_result", "tool_use_id": tu.id, "content": content}
                )

            messages.append({"role": "user", "content": tool_results})

        # Steps exhausted: force a final answer with no further tool calls.
        messages.append({"role": "user", "content": FINAL_ANSWER_NUDGE})
        final = self.llm.complete(messages, system=AGENT_SYSTEM_PROMPT, tools=None)
        self._accumulate(result, final)
        return self._finalize(result, final.text, retrieved)

    @staticmethod
    def _accumulate(result: AgentResult, resp: LLMResponse) -> None:
        result.input_tokens += resp.input_tokens
        result.output_tokens += resp.output_tokens
        result.latency_ms += resp.latency_ms
        result.cost_usd += resp.cost_usd

    @staticmethod
    def _finalize(result: AgentResult, answer: str, retrieved: list[str]) -> AgentResult:
        result.action = "answer"
        result.answer = answer
        result.retrieved_sources = retrieved
        # Citations = retrieved sources whose path appears in the answer text.
        result.citations = [s for s in retrieved if s in answer]
        return result
