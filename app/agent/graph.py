"""Builds and compiles the LangGraph StateGraph."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    GraphDeps,
    make_agent_node,
    make_compaction_node,
    make_tool_node,
    needs_tools,
    step_guard,
)
from app.agent.state import AgentState


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver):
    builder = StateGraph(AgentState)

    builder.add_node("agent", make_agent_node(deps))
    builder.add_node("tools", make_tool_node(deps))
    builder.add_node("compaction", make_compaction_node(deps))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        needs_tools,
        {"tools": "tools", "end": END},
    )
    builder.add_edge("tools", "compaction")
    builder.add_conditional_edges(
        "compaction",
        step_guard(deps),
        {"agent": "agent", "end": END},
    )

    return builder.compile(checkpointer=checkpointer)
