"""LangGraph nodes.

Loop: agent_node -> tool_node (if calls) -> compaction_check -> agent_node
- Over token budget: summarizer runs first, then back to agent_node.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from app.agent.state import AgentState
from app.config import Settings
from app.llm.client import LLMClient
from app.llm.prompts import build_instructions
from app.logging import get_logger
from app.memory.compaction import compact, count_tokens
from app.memory.entities import WorkingMemory
from app.repositories.base import OrderRepository, ProductRepository, ReturnRepository
from app.tools.runtime import ToolContext, execute
from app.tools.schemas import TOOL_SCHEMAS

log = get_logger(__name__)


@dataclass
class GraphDeps:
    llm: LLMClient
    products: ProductRepository
    orders: OrderRepository
    returns: ReturnRepository
    settings: Settings


def _wm(state: AgentState) -> WorkingMemory:
    wm = state.get("working_memory")
    if isinstance(wm, WorkingMemory):
        return wm
    if isinstance(wm, dict):
        return WorkingMemory.model_validate(wm)
    return WorkingMemory()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _thread_id(config: dict[str, Any] | None = None) -> str:
    return str(((config or {}).get("configurable") or {}).get("thread_id") or "thread")


def make_agent_node(deps: GraphDeps):
    async def agent_node(state: AgentState, config: dict[str, Any] | None = None) -> dict[str, Any]:
        wm = _wm(state)
        summary = state.get("summary", "") or ""
        instructions = build_instructions(wm.render_block(), summary)
        messages = list(state.get("messages", []))
        tid = _thread_id(config)

        response = await deps.llm.create_response(
            model=deps.settings.openai_model,
            instructions=instructions,
            input_items=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=deps.settings.openai_temperature,
            metadata={"node": "agent", "thread_id": tid[:40]},
        )

        new_messages = messages + response.raw_output
        step = int(state.get("step_count", 0)) + 1
        update: dict[str, Any] = {
            "messages": new_messages,
            "new_items": response.raw_output,
            "step_count": step,
            "last_response_id": response.response_id,
        }
        if response.function_calls:
            update["tool_audit"] = [
                {
                    "ts": _now(),
                    "kind": "function_call",
                    "call_id": c.call_id,
                    "name": c.name,
                    "arguments": c.arguments,
                }
                for c in response.function_calls
            ]
        else:
            update["tool_audit"] = [
                {
                    "ts": _now(),
                    "kind": "final_message",
                    "text_preview": (response.output_text or "")[:200],
                    "response_id": response.response_id,
                }
            ]
        return update

    return agent_node


def make_tool_node(deps: GraphDeps):
    async def tool_node(state: AgentState, config: dict[str, Any] | None = None) -> dict[str, Any]:
        messages = list(state.get("messages", []))
        answered: set[str | None] = {
            m.get("call_id") for m in messages if m.get("type") == "function_call_output"
        }
        pending = [
            m for m in messages
            if m.get("type") == "function_call" and m.get("call_id") not in answered
        ]
        if not pending:
            return {}

        tid = _thread_id(config)
        wm = _wm(state)
        ctx = ToolContext(
            thread_id=tid,
            products=deps.products,
            orders=deps.orders,
            returns=deps.returns,
            working_memory=wm,
        )

        results = await asyncio.gather(
            *(execute(c["call_id"], c["name"], c.get("arguments", "{}"), ctx) for c in pending)
        )

        # Compose working memory by applying mutations in order.
        for r in results:
            wm = r.working_memory
            ctx.working_memory = wm  # later tools (if any in next round) start from here

        tool_output_items: list[dict[str, Any]] = []
        audit: list[dict[str, Any]] = []
        for r in results:
            tool_output_items.append(
                {
                    "type": "function_call_output",
                    "call_id": r.call_id,
                    "output": json.dumps(r.output, default=str),
                }
            )
            audit.append(
                {
                    "ts": _now(),
                    "kind": "function_call_output",
                    "call_id": r.call_id,
                    "name": r.name,
                    "ok": bool(r.output.get("ok")),
                    "code": r.output.get("code"),
                }
            )

        return {
            "messages": messages + tool_output_items,
            "new_items": tool_output_items,
            "working_memory": wm.model_dump(mode="json"),
            "tool_audit": audit,
        }

    return tool_node


def make_compaction_node(deps: GraphDeps):
    async def compaction_node(state: AgentState) -> dict[str, Any]:
        wm = _wm(state)
        summary = state.get("summary", "") or ""
        messages = list(state.get("messages", []))
        total = count_tokens(messages, summary, wm.render_block())
        if total <= deps.settings.compaction_threshold_tokens:
            return {}

        log.info("compaction_triggered", token_total=total)
        result = await compact(
            messages,
            summary,
            deps.llm,
            deps.settings.openai_summarizer_model,
            deps.settings.keep_last_k_turns,
        )
        return {
            "messages": result.kept_messages,
            "new_items": [],
            "summary": result.summary,
            "tool_audit": [
                {
                    "ts": _now(),
                    "kind": "compaction",
                    "dropped": result.dropped,
                    "summary_chars": len(result.summary),
                }
            ],
        }

    return compaction_node


def needs_tools(state: AgentState) -> str:
    messages = state.get("messages", [])
    if not messages:
        return "end"
    answered = {
        m.get("call_id") for m in messages if m.get("type") == "function_call_output"
    }
    pending = any(
        m.get("type") == "function_call" and m.get("call_id") not in answered for m in messages
    )
    return "tools" if pending else "end"


def step_guard(deps: GraphDeps):
    def _guard(state: AgentState) -> str:
        if int(state.get("step_count", 0)) >= deps.settings.max_graph_steps:
            log.warning("max_steps_reached", steps=state.get("step_count"))
            return "end"
        return "agent"

    return _guard
