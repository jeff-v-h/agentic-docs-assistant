"""Offline tests for the LLM wrapper. No API key required — the SDK client is faked."""

from __future__ import annotations

from types import SimpleNamespace

from assistant.config import Settings, compute_cost
from assistant.llm import LLMClient


def _block(**kw):
    return SimpleNamespace(**kw)


class FakeMessages:
    def __init__(self, response):
        self._response = response
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return self._response


class FakeClient:
    def __init__(self, response):
        self.messages = FakeMessages(response)


def test_complete_parses_text_and_usage():
    resp = SimpleNamespace(
        content=[_block(type="text", text="Hello world")],
        usage=SimpleNamespace(input_tokens=1000, output_tokens=500),
        stop_reason="end_turn",
    )
    fake = FakeClient(resp)
    client = LLMClient(Settings(anthropic_api_key="x"), client=fake)

    out = client.complete([{"role": "user", "content": "hi"}], model="claude-opus-4-8")

    assert out.text == "Hello world"
    assert out.input_tokens == 1000
    assert out.output_tokens == 500
    assert out.stop_reason == "end_turn"
    assert not out.wants_tools
    # Cost matches the price table: 1000/1e6*5 + 500/1e6*25.
    assert out.cost_usd == compute_cost("claude-opus-4-8", 1000, 500)
    assert out.latency_ms >= 0.0


def test_complete_extracts_tool_uses():
    resp = SimpleNamespace(
        content=[
            _block(type="text", text="let me search"),
            _block(type="tool_use", id="tu_1", name="search_docs", input={"query": "chunk size"}),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=20),
        stop_reason="tool_use",
    )
    client = LLMClient(Settings(anthropic_api_key="x"), client=FakeClient(resp))

    out = client.complete([{"role": "user", "content": "hi"}], tools=[{"name": "search_docs"}])

    assert out.wants_tools
    assert len(out.tool_uses) == 1
    assert out.tool_uses[0].name == "search_docs"
    assert out.tool_uses[0].input == {"query": "chunk size"}


def test_thinking_flag_maps_to_request():
    resp = SimpleNamespace(
        content=[_block(type="text", text="ok")],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        stop_reason="end_turn",
    )
    fake = FakeClient(resp)
    client = LLMClient(Settings(anthropic_api_key="x"), client=fake)

    client.complete([{"role": "user", "content": "hi"}], thinking=True)
    assert fake.messages.last_kwargs["thinking"] == {"type": "adaptive"}

    client.complete([{"role": "user", "content": "hi"}], thinking=False)
    assert fake.messages.last_kwargs["thinking"] == {"type": "disabled"}


def test_json_schema_sets_structured_output_and_disables_thinking():
    resp = SimpleNamespace(
        content=[_block(type="text", text='{"verdict": "correct"}')],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        stop_reason="end_turn",
    )
    fake = FakeClient(resp)
    client = LLMClient(Settings(anthropic_api_key="x"), client=fake)

    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    client.complete([{"role": "user", "content": "judge"}], json_schema=schema)

    kwargs = fake.messages.last_kwargs
    assert kwargs["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
    assert kwargs["thinking"] == {"type": "disabled"}


def test_unknown_model_cost_is_zero():
    assert compute_cost("nonexistent-model", 1000, 1000) == 0.0
