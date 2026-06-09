"""Thin wrapper around the Anthropic SDK.

`LLMClient.complete()` is the single choke point through which every model call
flows — so usage, cost, and latency are captured in exactly one place. The
returned `LLMResponse` carries the parsed text, any tool-use blocks, the raw
content blocks (for faithful multi-turn replay), and instrumentation.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .config import Settings, compute_cost


class ToolUse(BaseModel):
    """A single tool-use request emitted by the model."""

    id: str
    name: str
    input: dict[str, Any]


class LLMResponse(BaseModel):
    """Everything one model call produces, plus instrumentation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    text: str = ""
    tool_uses: list[ToolUse] = Field(default_factory=list)
    stop_reason: str | None = None
    # Raw SDK content blocks — append verbatim as the assistant turn so thinking
    # blocks (with signatures) and tool_use blocks round-trip correctly.
    raw_content: list[Any] = Field(default_factory=list)

    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    @property
    def wants_tools(self) -> bool:
        return self.stop_reason == "tool_use" or bool(self.tool_uses)


class LLMClient:
    """Wraps `anthropic.Anthropic`. Inject a fake `client` in tests."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    @property
    def client(self) -> Any:
        """Lazily construct the real SDK client (needs an API key)."""
        if self._client is None:
            import anthropic

            if not self.settings.anthropic_api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Add it to your .env "
                    "(see .env.example) before running commands that call Claude."
                )
            self._client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        return self._client

    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        thinking: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Make one Messages API call and capture usage/cost/latency.

        - `thinking=True` enables adaptive thinking (Opus 4.8 supports only adaptive).
        - `json_schema`, when given, constrains output via structured outputs and
          disables thinking (used by the LLM judge for a validated verdict).
        """
        model = model or self.settings.chat_model

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        if json_schema is not None:
            kwargs["output_config"] = {"format": {"type": "json_schema", "schema": json_schema}}
            kwargs["thinking"] = {"type": "disabled"}
        else:
            kwargs["thinking"] = {"type": "adaptive"} if thinking else {"type": "disabled"}

        start = time.perf_counter()
        resp = self.client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        return self._parse(resp, model, latency_ms)

    @staticmethod
    def _parse(resp: Any, model: str, latency_ms: float) -> LLMResponse:
        text_parts: list[str] = []
        tool_uses: list[ToolUse] = []
        for block in resp.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_uses.append(ToolUse(id=block.id, name=block.name, input=dict(block.input)))

        usage = getattr(resp, "usage", None)
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0

        return LLMResponse(
            model=model,
            text="".join(text_parts).strip(),
            tool_uses=tool_uses,
            stop_reason=getattr(resp, "stop_reason", None),
            raw_content=list(resp.content),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=compute_cost(model, input_tokens, output_tokens),
        )
