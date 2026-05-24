from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.api.auth import require_api_key
from app.memory.entities import WorkingMemory

router = APIRouter(prefix="/v1/sessions", tags=["sessions"], dependencies=[Depends(require_api_key)])


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _first_user_text(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") in ("input_text", "output_text"):
                    return c.get("text", "")
    return ""


@router.get("")
async def list_sessions(request: Request, limit: int = Query(50, ge=1, le=200)):
    """List recent threads, newest first. Used by the UI's session sidebar."""

    pool = request.app.state.pg_pool
    graph = request.app.state.graph
    async with pool.connection() as conn, conn.cursor() as cur:
        # checkpoints table is created by LangGraph's AsyncPostgresSaver.setup()
        await cur.execute(
            """
            SELECT thread_id, MAX(checkpoint_id) AS latest
            FROM checkpoints
            GROUP BY thread_id
            ORDER BY latest DESC
            LIMIT %s
            """,
            (limit,),
        )
        rows = await cur.fetchall()

    sessions = []
    for thread_id, latest in rows:
        state = await graph.aget_state(_config(thread_id))
        if state is None or not state.values:
            continue
        msgs = state.values.get("messages", [])
        preview = _first_user_text(msgs)
        sessions.append(
            {
                "thread_id": thread_id,
                "preview": (preview[:80] + "…") if len(preview) > 80 else preview,
                "message_count": len(msgs),
                "updated_at": str(latest),
            }
        )
    return {"count": len(sessions), "sessions": sessions}


@router.get("/{thread_id}")
async def get_session(thread_id: str, request: Request):
    graph = request.app.state.graph
    state = await graph.aget_state(_config(thread_id))
    if state is None or not state.values:
        raise HTTPException(status_code=404, detail="session not found")
    values = state.values
    wm = values.get("working_memory")
    if isinstance(wm, WorkingMemory):
        wm_out = wm.model_dump(mode="json")
    else:
        wm_out = wm
    return {
        "thread_id": thread_id,
        "summary": values.get("summary", ""),
        "working_memory": wm_out,
        "message_count": len(values.get("messages", [])),
        "last_response_id": values.get("last_response_id"),
        "step_count": values.get("step_count", 0),
    }


@router.get("/{thread_id}/messages")
async def get_messages(thread_id: str, request: Request):
    graph = request.app.state.graph
    state = await graph.aget_state(_config(thread_id))
    if state is None or not state.values:
        return {"thread_id": thread_id, "messages": []}
    messages = state.values.get("messages", [])
    # Strip to a UI-friendly view: only user / assistant text and tool I/O previews.
    def _flatten(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            out = []
            for c in content:
                if isinstance(c, dict) and c.get("type") in ("output_text", "input_text"):
                    out.append(c.get("text", ""))
                elif isinstance(c, str):
                    out.append(c)
            return "".join(out)
        return ""

    view = []
    for m in messages:
        t = m.get("type")
        role = m.get("role")
        if t == "function_call":
            view.append(
                {"role": "tool_call", "name": m.get("name"), "arguments": m.get("arguments")}
            )
        elif t == "function_call_output":
            view.append(
                {"role": "tool_result", "call_id": m.get("call_id"), "output": m.get("output")}
            )
        elif role in ("user", "assistant", "system"):
            view.append({"role": role, "text": _flatten(m.get("content"))})
    return {"thread_id": thread_id, "messages": view}


@router.delete("/{thread_id}")
async def delete_session(thread_id: str, request: Request):
    graph = request.app.state.graph
    cp = graph.checkpointer
    # Best-effort cleanup; both APIs are versioned by LangGraph.
    try:
        await cp.adelete_thread(thread_id)  # type: ignore[attr-defined]
    except AttributeError:
        # Older API
        await cp.adelete({"configurable": {"thread_id": thread_id}})  # type: ignore[attr-defined]
    await request.app.state.redis.delete_session(thread_id)
    return {"thread_id": thread_id, "deleted": True}
