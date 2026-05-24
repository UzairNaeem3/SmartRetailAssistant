"""Compaction for the Responses-API message log.

When the running token total exceeds the threshold, we keep the most recent K
turns verbatim and ask the summariser model to compress everything older into
a single text block. The result is stored in `AgentState.summary` and injected
into the system prompt on every subsequent turn. Working memory is updated
separately and is never touched by compaction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import tiktoken

from app.llm.client import LLMClient
from app.llm.prompts import SUMMARIZER_INSTRUCTIONS


def _encoder() -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(messages: list[dict[str, Any]], summary: str, working_memory_block: str) -> int:
    enc = _encoder()
    n = len(enc.encode(summary)) + len(enc.encode(working_memory_block))
    for m in messages:
        # Responses-API items can be assistant/user messages or tool I/O dicts.
        n += len(enc.encode(json.dumps(m, default=str)))
    return n


def _is_turn_boundary(item: dict[str, Any]) -> bool:
    """A 'turn' starts at a user message. Used to keep last K turns intact."""

    if item.get("type") == "message":
        return item.get("role") == "user"
    # Plain {role, content} user message (when we haven't normalised to typed items yet).
    return item.get("role") == "user"


def split_keep_last_k(messages: list[dict[str, Any]], k: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (older, recent) where `recent` contains the last K user turns and
    every item that followed them. Function-call / function-call-output items
    are always kept with their owning turn."""

    if k <= 0 or not messages:
        return list(messages), []
    boundaries = [i for i, m in enumerate(messages) if _is_turn_boundary(m)]
    if len(boundaries) <= k:
        return [], list(messages)
    cut = boundaries[-k]
    return list(messages[:cut]), list(messages[cut:])


@dataclass
class CompactionResult:
    summary: str
    kept_messages: list[dict[str, Any]]
    dropped: int


async def compact(
    messages: list[dict[str, Any]],
    prior_summary: str,
    llm: LLMClient,
    summarizer_model: str,
    keep_last_k: int,
) -> CompactionResult:
    older, recent = split_keep_last_k(messages, keep_last_k)
    if not older:
        return CompactionResult(summary=prior_summary, kept_messages=list(messages), dropped=0)

    # Render older turns as plain text for the summariser. We don't need exact
    # fidelity here — just enough to preserve IDs and decisions.
    rendered_older = json.dumps(older, indent=None, default=str)

    payload = (
        f"PRIOR SUMMARY (may be empty):\n{prior_summary or '(none)'}\n\n"
        f"OLDER CONVERSATION ITEMS (JSON):\n{rendered_older}"
    )
    response = await llm.create_response(
        model=summarizer_model,
        instructions=SUMMARIZER_INSTRUCTIONS,
        input_items=[{"role": "user", "content": payload}],
        temperature=0.0,
    )
    raw = (response.output_text or "").strip()
    if raw == "NONE" or not raw:
        new_summary = prior_summary
    elif prior_summary:
        # Merge: the summariser is told to merge but we double-belt by keeping
        # the prior summary as a prefix if the new one is short enough that it
        # clearly only covers the latest dropped window.
        new_summary = raw if len(raw) > len(prior_summary) // 2 else f"{prior_summary}\n\n{raw}"
    else:
        new_summary = raw
    return CompactionResult(
        summary=new_summary,
        kept_messages=recent,
        dropped=len(older),
    )
