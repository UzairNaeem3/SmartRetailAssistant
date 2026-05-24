"""Thin async wrapper around the OpenAI Responses API.

This deliberately stays low-level: it forwards `input`, `instructions`, `tools`,
`tool_choice` directly so the agent node can drive multi-turn function-call
loops without fighting an abstraction. We add only:

  * retries on transient errors via `tenacity`
  * structured-log breadcrumbs (request id, latency, token usage)
  * a unified `LLMResponse` view that's easy to consume from the graph
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import openai
from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.logging import get_logger

log = get_logger(__name__)


@dataclass
class FunctionCall:
    call_id: str
    name: str
    arguments: str  # raw JSON string as returned by the model


@dataclass
class LLMResponse:
    response_id: str | None
    output_text: str
    function_calls: list[FunctionCall]
    raw_output: list[dict[str, Any]]  # serialised output items, ready to re-append to input
    usage: dict[str, int] = field(default_factory=dict)


def _serialise_output(output_items: list[Any]) -> list[dict[str, Any]]:
    """Convert the SDK's output objects back into plain dicts so we can store
    them in AgentState and feed them straight back into the next responses.create."""

    out: list[dict[str, Any]] = []
    for item in output_items:
        if hasattr(item, "model_dump"):
            out.append(item.model_dump(exclude_none=True))
        elif isinstance(item, dict):
            out.append(item)
        else:  # pragma: no cover - defensive
            out.append({"type": "unknown", "repr": repr(item)})
    return out


def _extract_function_calls(output_items: list[Any]) -> list[FunctionCall]:
    
    calls: list[FunctionCall] = []
    for item in output_items:
        item_type = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)
        if item_type != "function_call":
            continue
        get = (lambda k: getattr(item, k, None)) if not isinstance(item, dict) else item.get
        calls.append(
            FunctionCall(
                call_id=get("call_id"),
                name=get("name"),
                arguments=get("arguments") or "{}",
            )
        )
    return calls


class LLMClient:
    def __init__(self, api_key: str, timeout_s: float = 60.0):
        self._client = AsyncOpenAI(api_key=api_key, timeout=timeout_s)

    async def close(self) -> None:
        await self._client.close()

    async def ping(self) -> bool:
        # Cheapest call we can make: list models with limit semantics aren't
        # supported; we just trust constructor + handle errors at call sites.
        return True

    async def create_response(
        self,
        *,
        model: str,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        metadata: dict[str, str] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        
        retrying = AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential_jitter(initial=0.5, max=4.0),
            retry=retry_if_exception_type(
                (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError)
            ),
            reraise=True,
        )

        started = time.perf_counter()
        async for attempt in retrying:
            with attempt:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "instructions": instructions,
                    "input": input_items,
                    "store": False,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = tool_choice
                if metadata:
                    kwargs["metadata"] = metadata
                if temperature is not None:
                    kwargs["temperature"] = temperature

                response = await self._client.responses.create(**kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        raw_output = _serialise_output(list(response.output))

        usage = {}
        if response.usage is not None:
            usage = {
                "input_tokens": getattr(response.usage, "input_tokens", 0),
                "output_tokens": getattr(response.usage, "output_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0),
            }
        log.info(
            "llm_response",
            model=model,
            response_id=response.id,
            latency_ms=round(elapsed_ms, 1),
            **usage,
        )

        return LLMResponse(
            response_id=response.id,
            output_text=getattr(response, "output_text", "") or "",
            function_calls=_extract_function_calls(list(response.output)),
            raw_output=raw_output,
            usage=usage,
        )

    async def stream_response(
        self,
        *,
        model: str,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        metadata: dict[str, str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield normalised stream events for SSE.

        Each yielded dict has at minimum `{"event": <name>, ...payload}`.
        A terminal `{"event": "completed", "response": LLMResponse}` is emitted
        once so callers can update state without a second non-stream call.
        """

        kwargs: dict[str, Any] = {
            "model": model,
            "instructions": instructions,
            "input": input_items,
            "store": False,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        if metadata:
            kwargs["metadata"] = metadata

        async with self._client.responses.stream(**kwargs) as stream:  # type: ignore[arg-type]
            async for event in stream:
                ev_type = getattr(event, "type", "")
                if ev_type.endswith("output_text.delta"):
                    yield {"event": "token", "delta": getattr(event, "delta", "")}
                elif ev_type.endswith("function_call_arguments.delta"):
                    yield {
                        "event": "tool_args_delta",
                        "call_id": getattr(event, "call_id", None) or getattr(event, "item_id", None),
                        "delta": getattr(event, "delta", ""),
                    }
                elif ev_type.endswith(".completed") and ev_type != "response.completed":
                    # individual item completed — skip
                    continue
                elif ev_type == "response.completed":
                    break
                elif ev_type == "error":
                    yield {"event": "error", "message": getattr(event, "message", "stream error")}
                    return
            final = await stream.get_final_response()
            raw_output = _serialise_output(list(final.output))
            usage = {}
            if final.usage is not None:
                usage = {
                    "input_tokens": getattr(final.usage, "input_tokens", 0),
                    "output_tokens": getattr(final.usage, "output_tokens", 0),
                    "total_tokens": getattr(final.usage, "total_tokens", 0),
                }
            yield {
                "event": "completed",
                "response": LLMResponse(
                    response_id=final.id,
                    output_text=getattr(final, "output_text", "") or "",
                    function_calls=_extract_function_calls(list(final.output)),
                    raw_output=raw_output,
                    usage=usage,
                ),
            }
