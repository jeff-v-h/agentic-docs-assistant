"""Agent tool definitions.

Tool input shapes are declared as pydantic models (single source of truth),
and their JSON schemas are emitted in the Anthropic tool format. The same
models validate the arguments the model sends back — no hand-written schemas,
no regex parsing.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# Tool name constants — referenced by the agent loop.
SEARCH_DOCS = "search_docs"
ASK_CLARIFYING_QUESTION = "ask_clarifying_question"
ESCALATE = "escalate"


class SearchDocsInput(BaseModel):
    query: str = Field(description="The search query to find relevant documentation chunks.")
    k: int = Field(default=5, ge=1, le=20, description="How many chunks to retrieve.")


class AskClarifyingQuestionInput(BaseModel):
    question: str = Field(
        description="A concise question to ask the user when their request is ambiguous."
    )


class EscalateInput(BaseModel):
    reason: str = Field(description="Why this query should be handed off to a human.")


# name -> input model, used to validate tool arguments.
INPUT_MODELS: dict[str, type[BaseModel]] = {
    SEARCH_DOCS: SearchDocsInput,
    ASK_CLARIFYING_QUESTION: AskClarifyingQuestionInput,
    ESCALATE: EscalateInput,
}

_DESCRIPTIONS: dict[str, str] = {
    SEARCH_DOCS: (
        "Search the documentation corpus and return the top-k most relevant chunks, "
        "each with its source document and a relevance score. Use this before "
        "answering any factual question."
    ),
    ASK_CLARIFYING_QUESTION: (
        "Ask the user a clarifying question. Use ONLY when the request is genuinely "
        "ambiguous and you cannot retrieve a meaningful answer without more detail."
    ),
    ESCALATE: (
        "Hand the request off to a human. Use when the question needs an action or "
        "information that the documentation cannot provide."
    ),
}


def _tool_def(name: str, model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema.pop("title", None)
    return {"name": name, "description": _DESCRIPTIONS[name], "input_schema": schema}


def anthropic_tools() -> list[dict[str, Any]]:
    """Return all tool definitions in the Anthropic Messages API format."""
    return [_tool_def(name, model) for name, model in INPUT_MODELS.items()]
