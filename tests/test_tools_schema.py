"""Offline tests: tool definitions emit valid Anthropic schemas and validate args."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from assistant.tools import (
    ASK_CLARIFYING_QUESTION,
    INPUT_MODELS,
    SEARCH_DOCS,
    SearchDocsInput,
    anthropic_tools,
)


def test_anthropic_tools_shape():
    tools = anthropic_tools()
    names = {t["name"] for t in tools}
    assert names == set(INPUT_MODELS)
    for tool in tools:
        assert tool["description"]
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert "properties" in schema
        assert "title" not in schema  # stripped for cleanliness


def test_search_docs_schema_requires_query_only():
    schema = next(t["input_schema"] for t in anthropic_tools() if t["name"] == SEARCH_DOCS)
    assert "query" in schema["properties"]
    assert "k" in schema["properties"]
    assert schema["required"] == ["query"]  # k has a default


def test_search_input_defaults_and_bounds():
    assert SearchDocsInput(query="x").k == 5
    with pytest.raises(ValidationError):
        SearchDocsInput(query="x", k=0)  # ge=1
    with pytest.raises(ValidationError):
        SearchDocsInput(query="x", k=99)  # le=20


def test_clarify_input_validation():
    model = INPUT_MODELS[ASK_CLARIFYING_QUESTION]
    assert model(question="which version?").question == "which version?"
    with pytest.raises(ValidationError):
        model()  # question is required
