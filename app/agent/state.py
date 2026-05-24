"""LangGraph state schema.

`messages` is a list of Responses-API items (dicts), not LangChain BaseMessage
objects. We keep it as raw dicts because that's exactly what `responses.create`
expects in `input=[...]` and what `response.output` returns — no conversion
required between calls.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict
from app.memory.entities import WorkingMemory


def _replace(_: Any, new: Any) -> Any:
    """Reducer: last write wins (used for scalars set by a single node per step)."""

    return new


def _extend_list(prev: list[Any] | None, new: list[Any] | None) -> list[Any]:
    return [*(prev or []), *(new or [])]


class AgentState(TypedDict, total=False):
    # Conversation items in Responses-API format (messages + function_call +
    # function_call_output dicts). We deliberately do NOT use add_messages as a
    # reducer here because we sometimes need to REPLACE the list (during
    # compaction); nodes return the full new list each step.
    messages: Annotated[list[dict[str, Any]], _replace]

    # Compressed older context produced by the summariser.
    summary: Annotated[str, _replace]

    # Structured short-term entities (last order id, last products, etc).
    # Stored as a dict in the checkpoint; convert with WorkingMemory.model_validate.
    working_memory: Annotated[dict[str, Any], _replace]

    # Append-only audit of tool calls + responses this thread has emitted.
    # Used by the guardrails node for citation checks.
    tool_audit: Annotated[list[dict[str, Any]], _extend_list]

    # Counter to bound the per-turn graph walk.
    step_count: Annotated[int, _replace]

    # Last assistant response id from the OpenAI Responses API (for traceability).
    last_response_id: Annotated[str | None, _replace]

    # Items added by the most recent node step (assistant message, function_call
    # items, function_call_output items). Reset each step so SSE only streams
    # what is genuinely new and does not re-emit historic messages.
    new_items: Annotated[list[dict[str, Any]], _replace]


__all__ = ["AgentState"]
