"""Chat endpoint — streams LangGraph events as SSE.

The graph drives the OpenAI Responses-API loop and persists state via the
Postgres checkpointer. Each chat turn:

  1. Acquires a per-thread Redis lock (serialises concurrent requests).
  2. Invokes the graph with the new user message appended to checkpointed state.
  3. Streams LangGraph `astream` updates as SSE.

We use `astream` with `stream_mode="updates"` because we want node-level
transitions (agent / tools / compaction) surfaced to the client trace panel.
Token-level streaming inside the agent_node could be wired in by switching to
`astream_events` and projecting `on_llm_new_token`, but that would require
running the LLM via LangChain — we run the OpenAI Responses API directly to
keep the contract first-class. Token-level UX is added with a tiny "thinking"
indicator on the UI side; node updates carry partial assistant text and tool
calls.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.api.auth import require_api_key
from app.api.rate_limit import rate_limit
from app.config import get_settings
from app.logging import get_logger, thread_id_var
from app.memory.entities import WorkingMemory

log = get_logger(__name__)
router = APIRouter(prefix="/v1/chat", tags=["chat"], dependencies=[Depends(require_api_key)])


class ChatRequest(BaseModel):
    thread_id: str | None = Field(default=None)
    message: str = Field(..., min_length=1)


def _new_user_message(text: str) -> dict[str, Any]:
    """Responses-API input item for a user turn."""

    return {
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _extract_text_from_message(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


async def _seed_state(graph, thread_id: str, user_text: str) -> dict[str, Any]:
    """Compose the next state-input for the graph.

    LangGraph merges what we pass with the checkpointed state via reducers. We
    only need to supply the additive bits: the new user message and seed
    working memory if first turn.
    """

    state = await graph.aget_state(_config(thread_id))
    prev_messages = state.values.get("messages", []) if state and state.values else []
    prev_wm = state.values.get("working_memory") if state and state.values else None

    next_messages = list(prev_messages) + [_new_user_message(user_text)]
    if isinstance(prev_wm, dict):
        wm_dict = prev_wm
    elif isinstance(prev_wm, WorkingMemory):
        wm_dict = prev_wm.model_dump(mode="json")
    else:
        wm_dict = WorkingMemory().model_dump(mode="json")

    return {
        "messages": next_messages,
        "working_memory": wm_dict,
        "summary": (state.values.get("summary") if state and state.values else "") or "",
        "step_count": 0,
        "tool_audit": [],
        "last_response_id": (state.values.get("last_response_id") if state and state.values else None),
    }


def _render_node_update(node: str, update: dict[str, Any] | None) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not update:
        return events
    # Stream only what the node added in THIS step. Reading from `new_items`
    # (set by every node) avoids re-emitting historic assistant messages on
    # subsequent agent passes.
    new_items = update.get("new_items") or []
    if node == "agent":
        for m in new_items:
            if m.get("type") == "function_call":
                events.append(
                    {
                        "event": "tool_call",
                        "data": json.dumps(
                            {
                                "call_id": m.get("call_id"),
                                "name": m.get("name"),
                                "arguments": m.get("arguments"),
                            }
                        ),
                    }
                )
            elif m.get("type") == "message" and m.get("role") == "assistant":
                text = _extract_text_from_message(m)
                if text:
                    events.append({"event": "message", "data": json.dumps({"text": text})})
    elif node == "tools":
        for m in new_items:
            if m.get("type") == "function_call_output":
                events.append(
                    {
                        "event": "tool_result",
                        "data": json.dumps(
                            {"call_id": m.get("call_id"), "output": m.get("output")}
                        ),
                    }
                )
    elif node == "compaction":
        audit = update.get("tool_audit") or []
        for entry in audit:
            if entry.get("kind") == "compaction":
                events.append({"event": "compaction", "data": json.dumps(entry)})
    return events


@router.post("/stream", dependencies=[Depends(rate_limit)])
async def chat_stream(req: ChatRequest, request: Request):
    settings = get_settings()
    thread_id = req.thread_id or uuid.uuid4().hex
    thread_id_var.set(thread_id)
    graph = request.app.state.graph
    redis = request.app.state.redis

    try:
        # We do the lock acquisition outside the generator so 409 surfaces
        # synchronously as an HTTP error, not a half-open SSE stream.
        lock_cm = redis.turn_lock(thread_id, settings.turn_lock_ttl_ms)
        await lock_cm.__aenter__()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))

    async def event_gen() -> AsyncIterator[dict[str, Any]]:
        sent_call_ids: set[str] = set()
        sent_results: set[str] = set()
        try:
            yield {"event": "ready", "data": json.dumps({"thread_id": thread_id})}
            seeded = await _seed_state(graph, thread_id, req.message)
            async for chunk in graph.astream(
                seeded, _config(thread_id), stream_mode="updates"
            ):
                # chunk shape: {node_name: state_update_dict}
                for node, update in chunk.items():
                    for ev in _render_node_update(node, update):
                        ev_type = ev.get("event")
                        if ev_type == "tool_call":
                            cid = json.loads(ev["data"]).get("call_id")
                            if cid in sent_call_ids:
                                continue
                            sent_call_ids.add(cid)
                        elif ev_type == "tool_result":
                            cid = json.loads(ev["data"]).get("call_id")
                            if cid in sent_results:
                                continue
                            sent_results.add(cid)
                        yield ev
            yield {"event": "done", "data": json.dumps({"thread_id": thread_id})}
        except Exception as e:  # pragma: no cover - propagate as SSE error
            log.exception("chat_stream_error")
            yield {"event": "error", "data": json.dumps({"message": str(e)})}
        finally:
            await lock_cm.__aexit__(None, None, None)

    return EventSourceResponse(event_gen())


@router.post("", dependencies=[Depends(rate_limit)])
async def chat(req: ChatRequest, request: Request):
    """Non-streaming fallback. Runs the graph to completion and returns the
    final assistant message + audit trail."""

    settings = get_settings()
    thread_id = req.thread_id or uuid.uuid4().hex
    thread_id_var.set(thread_id)
    graph = request.app.state.graph
    redis = request.app.state.redis

    async with redis.turn_lock(thread_id, settings.turn_lock_ttl_ms):
        seeded = await _seed_state(graph, thread_id, req.message)
        final_state = await graph.ainvoke(seeded, _config(thread_id))

    messages = final_state.get("messages", [])
    assistant_text = ""
    for m in reversed(messages):
        if m.get("type") == "message" and m.get("role") == "assistant":
            assistant_text = _extract_text_from_message(m)
            break

    return {
        "thread_id": thread_id,
        "reply": assistant_text,
        "step_count": final_state.get("step_count", 0),
        "last_response_id": final_state.get("last_response_id"),
        "tool_audit": final_state.get("tool_audit", [])[-20:],
    }
