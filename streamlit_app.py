"""Streamlit chat UI for the Smart Retail Assistant.

Run with:
    uv run streamlit run streamlit_app.py

Talks to the FastAPI backend over SSE. The thread_id is persisted in
st.query_params so a page refresh keeps the same conversation.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field

import httpx
import streamlit as st

API_URL = os.getenv("SRA_API_URL", "http://localhost:8000")
API_KEY = os.getenv("SRA_API_KEY", "")

SUGGESTED_PROMPTS = [
    ("🔍", "Browse products", "Show me everything wireless you sell."),
    ("📦", "Track an order", "Where is my order? It is ORD-12345"),
    ("↩️", "Start a return", "Please return order ORD-999 for me."),
    ("🎧", "Find something specific", "Got any noise cancelling headphones?"),
]


@dataclass
class TraceEntry:
    kind: str  # "tool_call" | "tool_result" | "compaction"
    payload: dict


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant"
    text: str  # final answer (after any tool round-trip)
    preface: str = ""  # assistant text emitted BEFORE tool calls, if any
    trace: list[TraceEntry] = field(default_factory=list)


def _init_state() -> None:
    if "thread_id" not in st.session_state:
        qp_tid = st.query_params.get("tid")
        st.session_state.thread_id = qp_tid or uuid.uuid4().hex
        st.query_params["tid"] = st.session_state.thread_id
    if "messages" not in st.session_state:
        st.session_state.messages = []  # type: ignore[assignment]
        _load_history(st.session_state.thread_id)
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "is_streaming" not in st.session_state:
        st.session_state.is_streaming = False


def _auth_headers() -> dict[str, str]:
    return {"x-api-key": API_KEY} if API_KEY else {}


def _load_history(thread_id: str) -> None:
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(
                f"{API_URL}/v1/sessions/{thread_id}/messages", headers=_auth_headers()
            )
        if r.status_code != 200:
            return
        msgs: list[ChatMessage] = []
        for m in r.json().get("messages", []):
            role = m.get("role")
            if role == "user":
                msgs.append(ChatMessage(role="user", text=m.get("text", "")))
            elif role == "assistant":
                if msgs and msgs[-1].role == "assistant":
                    msgs[-1].text += m.get("text", "")
                else:
                    msgs.append(ChatMessage(role="assistant", text=m.get("text", "")))
        st.session_state.messages = msgs
    except Exception as e:
        st.warning(f"Could not load history: {e}")


def _iter_sse(thread_id: str, user_text: str):
    """Yield (event_name, payload_dict) tuples from the chat stream."""
    body = {"thread_id": thread_id, "message": user_text}
    with httpx.Client(timeout=120.0) as client:
        with client.stream(
            "POST",
            f"{API_URL}/v1/chat/stream",
            json=body,
            headers={**_auth_headers(), "accept": "text/event-stream"},
        ) as r:
            r.raise_for_status()
            event_name = None
            data_buf: list[str] = []
            for raw_line in r.iter_lines():
                line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
                if line == "":
                    if event_name and data_buf:
                        try:
                            payload = json.loads("\n".join(data_buf))
                        except json.JSONDecodeError:
                            payload = {"raw": "\n".join(data_buf)}
                        yield event_name, payload
                    event_name = None
                    data_buf = []
                    continue
                if line.startswith("event:"):
                    event_name = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_buf.append(line[len("data:"):].lstrip())


def _render_trace(slot, entries: list[TraceEntry]) -> None:
    if not entries:
        return
    lines: list[str] = []
    for e in entries:
        if e.kind == "tool_call":
            lines.append(
                f"**→ {e.payload.get('name')}** `{e.payload.get('arguments', '{}')}`"
            )
        elif e.kind == "tool_result":
            out = e.payload.get("output", "")
            if isinstance(out, str):
                try:
                    parsed = json.loads(out)
                    pretty = json.dumps(parsed, indent=2)[:800]
                except Exception:
                    pretty = out[:800]
            else:
                pretty = json.dumps(out, indent=2)[:800]
            lines.append(f"**← result**\n```json\n{pretty}\n```")
        elif e.kind == "compaction":
            lines.append(
                f"**⤓ compaction** dropped={e.payload.get('dropped')} "
                f"summary_chars={e.payload.get('summary_chars')}"
            )
    slot.markdown("\n\n".join(lines))


def _reset() -> None:
    new_tid = uuid.uuid4().hex
    st.session_state.thread_id = new_tid
    st.session_state.messages = []
    st.query_params["tid"] = new_tid


def _switch_to(thread_id: str) -> None:
    st.session_state.thread_id = thread_id
    st.query_params["tid"] = thread_id
    st.session_state.messages = []
    _load_history(thread_id)


def _list_sessions() -> list[dict]:
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(f"{API_URL}/v1/sessions", headers=_auth_headers())
        if r.status_code != 200:
            return []
        return r.json().get("sessions", [])
    except Exception:
        return []


def _delete_thread(thread_id: str) -> None:
    try:
        with httpx.Client(timeout=10.0) as client:
            client.delete(f"{API_URL}/v1/sessions/{thread_id}", headers=_auth_headers())
    except Exception:
        pass
    if thread_id == st.session_state.thread_id:
        _reset()


def _set_prompt(text: str) -> None:
    # Append the user message immediately so the welcome screen (and its
    # suggestion cards) is hidden on the next render — no ghost cards, no
    # duplicate submissions.
    st.session_state.messages.append(ChatMessage(role="user", text=text))
    st.session_state.pending_prompt = text


# ---------- Theming ----------

def _inject_css() -> None:
    css = """
    <style>
      :root {
        --bg: #fafbfc;
        --panel: #ffffff;
        --sidebar: #f4f6fa;
        --border: rgba(15,23,42,0.08);
        --border-strong: rgba(15,23,42,0.16);
        --text: #1a2330;
        --muted: #6b7785;
        --accent: #2563eb;
        --accent-grad: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        --hover: rgba(15,23,42,0.04);
        --active: rgba(37,99,235,0.10);
        --active-border: rgba(37,99,235,0.40);
        --bubble-user: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        --bubble-user-text: #ffffff;
        --bubble-assistant: #f1f3f7;
        --code-bg: #f5f7fa;
        --shadow-accent: 0 4px 14px rgba(37,99,235,0.22);
        --shadow-hero: 0 10px 30px rgba(37,99,235,0.28);
      }

      html, body, .stApp,
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"],
      [data-testid="stMainBlockContainer"],
      [data-testid="stBottomBlockContainer"],
      [data-testid="stBottom"] {
        background: var(--bg) !important;
        color: var(--text) !important;
      }
      [data-testid="stHeader"] { background: transparent !important; }
      [data-testid="stBottom"] > div { background: var(--bg) !important; }
      .main .block-container { padding-top: 2rem; max-width: 820px; }

      h1, h2, h3, h4, h5, h6, p, span, div, label, li { color: var(--text); }
      a { color: var(--accent); }
      code, pre { background: var(--code-bg) !important; border-radius: 6px; color: var(--text) !important; }

      /* ---------- Sidebar ---------- */
      section[data-testid="stSidebar"] {
        background: var(--sidebar) !important;
        border-right: 1px solid var(--border);
      }
      section[data-testid="stSidebar"] > div { padding-top: 0.5rem; }

      .brand-row {
        display: flex; align-items: center; gap: 0.6rem;
        padding: 0.2rem 0.25rem 0.5rem;
      }
      .meta-chip {
        display: flex; flex-direction: column; gap: 2px;
        padding: 0.45rem 0.6rem;
        margin: 0.4rem 0 0.6rem;
        background: var(--hover);
        border: 1px solid var(--border);
        border-radius: 8px;
        font-size: 0.7rem;
        color: var(--muted);
      }
      .meta-chip code {
        background: transparent !important;
        padding: 0 !important;
        color: var(--text) !important;
        font-size: 0.7rem;
      }
      .meta-row { line-height: 1.35; }
      .brand-logo {
        width: 32px; height: 32px; border-radius: 9px;
        background: var(--accent-grad);
        display: flex; align-items: center; justify-content: center;
        font-size: 1.05rem; color: #fff;
        box-shadow: var(--shadow-accent);
      }
      .brand-title { font-weight: 700; font-size: 1.02rem; line-height: 1.1; }
      .brand-sub { color: var(--muted); font-size: 0.74rem; margin-top: 1px; }

      .group-label {
        color: var(--muted);
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 0.9rem 0 0.3rem 0.35rem;
      }

      /* Sidebar buttons — chat rows */
      section[data-testid="stSidebar"] .stButton button,
      section[data-testid="stSidebar"] .stButton button > div,
      section[data-testid="stSidebar"] [data-testid^="stBaseButton"] {
        background: transparent !important;
        background-color: transparent !important;
        box-shadow: none !important;
      }
      section[data-testid="stSidebar"] .stButton button {
        border: 1px solid transparent !important;
        color: var(--text) !important;
        text-align: left !important;
        justify-content: flex-start !important;
        font-weight: 400 !important;
        font-size: 0.82rem !important;
        padding: 0.28rem 0.55rem !important;
        border-radius: 7px !important;
        line-height: 1.25 !important;
        min-height: 0 !important;
        height: auto !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        transition: background 100ms ease, border-color 100ms ease;
      }
      section[data-testid="stSidebar"] .stButton button * { color: var(--text) !important; }
      section[data-testid="stSidebar"] .stButton button:hover {
        background: var(--hover) !important;
        background-color: var(--hover) !important;
        border-color: var(--border) !important;
      }
      section[data-testid="stSidebar"] .stButton button p {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin: 0;
      }

      /* New chat — primary pill (uses Streamlit type="primary") */
      section[data-testid="stSidebar"] .stButton button[kind="primary"],
      section[data-testid="stSidebar"] .stButton button[kind="primary"] > div {
        background: var(--accent-grad) !important;
        background-color: var(--accent) !important;
        color: #fff !important;
        border: none !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        text-align: center !important;
        justify-content: center !important;
        padding: 0.38rem 0.6rem !important;
        border-radius: 8px !important;
        min-height: 0 !important;
        height: auto !important;
        box-shadow: var(--shadow-accent) !important;
      }
      section[data-testid="stSidebar"] .stButton button[kind="primary"] * {
        color: #fff !important;
      }
      section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover {
        filter: brightness(1.08);
      }

      .active-row .stButton > button {
        background: var(--active) !important;
        border-color: var(--active-border) !important;
        font-weight: 500;
      }

      /* Delete button — smaller, muted */
      .del-col .stButton > button {
        color: var(--muted) !important;
        padding: 0.42rem 0.3rem !important;
        font-size: 0.85rem !important;
        opacity: 0.5;
      }
      .del-col .stButton > button:hover {
        opacity: 1;
        color: #ef4444 !important;
      }

      .sidebar-footer {
        color: var(--muted);
        font-size: 0.7rem;
        margin-top: 0.8rem;
        padding: 0.4rem 0.35rem;
        border-top: 1px solid var(--border);
      }
      .sidebar-footer code {
        background: var(--hover) !important;
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.7rem;
      }

      section[data-testid="stSidebar"] hr {
        border-color: var(--border);
        margin: 0.6rem 0;
      }

      /* ---------- Main: welcome / hero ---------- */
      .hero { text-align: center; padding: 3rem 1rem 1rem; }
      .hero-logo {
        width: 64px; height: 64px; border-radius: 18px;
        margin: 0 auto 1rem;
        background: var(--accent-grad);
        display: flex; align-items: center; justify-content: center;
        font-size: 2rem;
        box-shadow: var(--shadow-hero);
      }
      .hero h1 {
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0 0 0.4rem;
        background: var(--accent-grad);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
      }
      .hero p {
        color: var(--muted);
        font-size: 0.98rem;
        margin: 0 0 2rem;
      }

      /* Default button look (suggestion cards) — sidebar/primary rules override below */
      .stButton button,
      .stButton button > div {
        background: var(--panel) !important;
        background-color: var(--panel) !important;
        border-radius: 14px !important;
      }
      .stButton button {
        width: 100%;
        border: 1px solid var(--border) !important;
        padding: 1rem 1rem !important;
        text-align: left !important;
        justify-content: flex-start !important;
        color: var(--text) !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        height: auto !important;
        min-height: 78px;
        white-space: normal !important;
        line-height: 1.35;
        box-shadow: none !important;
        transition: all 140ms ease;
      }
      .stButton button * { color: var(--text) !important; }
      .stButton button:hover {
        border-color: var(--active-border) !important;
        background: var(--panel) !important;
        background-color: var(--panel) !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.12) !important;
      }

      /* ---------- Chat bubbles ---------- */
      [data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        padding: 0.4rem 0 !important;
      }
      [data-testid="stChatMessage"] > div:last-child {
        background: var(--bubble-assistant) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
        padding: 0.6rem 0.95rem !important;
        color: var(--text) !important;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) > div:last-child,
      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) > div:last-child {
        background: var(--bubble-user) !important;
        color: var(--bubble-user-text) !important;
        border: none !important;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) > div:last-child *,
      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) > div:last-child * {
        color: var(--bubble-user-text) !important;
      }

      /* Chat input — pill */
      [data-testid="stChatInput"],
      [data-testid="stChatInput"] > div,
      [data-testid="stChatInput"] > div > div,
      [data-testid="stChatInputContainer"],
      [data-testid="stChatInputTextArea"],
      [data-baseweb="textarea"],
      [data-baseweb="base-input"] {
        background: var(--panel) !important;
        background-color: var(--panel) !important;
        border-radius: 26px !important;
      }
      [data-testid="stChatInput"] {
        border: 1px solid var(--border) !important;
        box-shadow: 0 4px 18px rgba(0,0,0,0.08);
      }
      [data-testid="stChatInput"] textarea {
        background: var(--panel) !important;
        background-color: var(--panel) !important;
        color: var(--text) !important;
        caret-color: var(--accent);
        border: none !important;
      }
      [data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; }
      [data-testid="stChatInput"]:focus-within {
        border-color: var(--accent) !important;
      }
      [data-testid="stChatInput"] button {
        background: transparent !important;
        color: var(--muted) !important;
      }
      [data-testid="stChatInput"] button:hover { color: var(--accent) !important; }

      /* Expander (trace) */
      [data-testid="stExpander"],
      [data-testid="stExpander"] details,
      [data-testid="stExpander"] summary,
      [data-testid="stExpander"] details[open] > summary,
      [data-testid="stExpander"] > div,
      [data-testid="stExpanderDetails"] {
        background: var(--panel) !important;
        background-color: var(--panel) !important;
        color: var(--text) !important;
      }
      [data-testid="stExpander"] {
        border: 1px solid var(--border) !important;
        border-radius: 10px;
        margin-top: 0.4rem;
        overflow: hidden;
      }
      [data-testid="stExpander"] summary {
        color: var(--muted) !important;
        font-size: 0.82rem;
      }
      [data-testid="stExpander"] summary:hover {
        background: var(--hover) !important;
      }


      /* Scrollbar polish */
      ::-webkit-scrollbar { width: 8px; height: 8px; }
      ::-webkit-scrollbar-thumb {
        background: var(--border-strong);
        border-radius: 8px;
      }
      ::-webkit-scrollbar-track { background: transparent; }

      /* Hide Streamlit chrome we don't need */
      #MainMenu, footer { visibility: hidden; }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def _bucket_for(updated_at: str) -> str:
    """Group a session by recency."""
    from datetime import datetime, timezone

    try:
        ts = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    except Exception:
        return "Older"
    now = datetime.now(timezone.utc)
    days = (now.date() - ts.date()).days
    if days <= 0:
        return "Today"
    if days == 1:
        return "Yesterday"
    if days <= 7:
        return "Previous 7 days"
    if days <= 30:
        return "Previous 30 days"
    return "Older"


def _truncate(text: str, n: int = 38) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _render_sidebar() -> None:
    current = st.session_state.thread_id
    with st.sidebar:
        # Brand
        st.markdown(
            "<div class='brand-row'>"
            "<div class='brand-logo'>🛍️</div>"
            "<div><div class='brand-title'>Aria</div>"
            "<div class='brand-sub'>Smart Retail Assistant</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        # Session + API info chip
        st.markdown(
            f"<div class='meta-chip'>"
            f"<span class='meta-row'>Session · <code>{current[:8]}…</code></span>"
            f"<span class='meta-row'>API · <code>{API_URL}</code></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # New chat (type="primary" — styled via button[kind="primary"] in CSS)
        st.button(
            "＋  New chat",
            on_click=_reset,
            use_container_width=True,
            key="new_chat_btn",
            type="primary",
        )

        # Sessions
        sessions = _list_sessions()
        if not sessions:
            st.markdown(
                "<div style='color:var(--muted);font-size:0.8rem;"
                "padding:1rem 0.4rem;text-align:center;'>"
                "Your conversations will appear here.</div>",
                unsafe_allow_html=True,
            )
        else:
            buckets: dict[str, list[dict]] = {}
            for s in sessions:
                buckets.setdefault(_bucket_for(s.get("updated_at", "")), []).append(s)

            order = ["Today", "Yesterday", "Previous 7 days", "Previous 30 days", "Older"]
            for group in order:
                if not buckets.get(group):
                    continue
                st.markdown(f"<div class='group-label'>{group}</div>", unsafe_allow_html=True)
                for s in buckets[group]:
                    tid = s["thread_id"]
                    label = _truncate(s.get("preview") or f"Untitled · {tid[:6]}")
                    active = tid == current
                    if active:
                        st.markdown("<div class='active-row'>", unsafe_allow_html=True)
                    row = st.columns([0.85, 0.15], gap="small")
                    with row[0]:
                        st.button(
                            label,
                            key=f"sess_{tid}",
                            on_click=_switch_to,
                            args=(tid,),
                            use_container_width=True,
                        )
                    with row[1]:
                        st.markdown("<div class='del-col'>", unsafe_allow_html=True)
                        st.button(
                            "✕",
                            key=f"del_{tid}",
                            on_click=_delete_thread,
                            args=(tid,),
                            use_container_width=True,
                        )
                        st.markdown("</div>", unsafe_allow_html=True)
                    if active:
                        st.markdown("</div>", unsafe_allow_html=True)



def _render_welcome() -> None:
    st.markdown(
        "<div class='hero'>"
        "<div class='hero-logo'>🛍️</div>"
        "<h1>How can I help you today?</h1>"
        "<p>Ask Aria about products, orders, returns — or pick a starting point below.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='suggestions'>", unsafe_allow_html=True)
    cols = st.columns(2, gap="small")
    for i, (emoji, title, prompt) in enumerate(SUGGESTED_PROMPTS):
        with cols[i % 2]:
            st.button(
                f"{emoji}  **{title}**\n\n{prompt}",
                key=f"sugg_{i}",
                on_click=_set_prompt,
                args=(prompt,),
                use_container_width=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)


def _stream_assistant_response(user_text: str) -> None:
    """Stream the assistant response into a single bubble.

    Inside the bubble, order is preserved:
      [optional preface text]  →  [trace expander]  →  [final answer text]
    """
    msg = ChatMessage(role="assistant", text="")
    with st.chat_message("assistant"):
        preface_slot = st.empty()
        trace_holder = st.empty()
        text_slot = st.empty()
        text_slot.markdown("_Thinking…_")

        trace_slot = None
        seen_tool = False
        seen_message_texts: set[str] = set()

        def _ensure_trace_slot():
            nonlocal trace_slot
            if trace_slot is None:
                with trace_holder.container():
                    with st.expander("🔧 Agent trace", expanded=False):
                        trace_slot = st.empty()

        try:
            for event, payload in _iter_sse(st.session_state.thread_id, user_text):
                if event == "message":
                    chunk = payload.get("text", "")
                    if not chunk:
                        continue
                    # Backend sometimes re-emits the same assistant message
                    # text on a subsequent agent pass — drop the duplicate.
                    key = chunk.strip()
                    if key and key in seen_message_texts:
                        continue
                    seen_message_texts.add(key)
                    if not seen_tool:
                        # Pre-tool messages are preface (e.g. "let me check…").
                        # Once tools have run, subsequent message chunks are
                        # the real answer.
                        msg.preface += chunk
                        preface_slot.markdown(msg.preface)
                    else:
                        msg.text += chunk
                        text_slot.markdown(msg.text)
                elif event in ("tool_call", "tool_result", "compaction"):
                    seen_tool = True
                    msg.trace.append(TraceEntry(kind=event, payload=payload))
                    _ensure_trace_slot()
                    _render_trace(trace_slot, msg.trace)
                    # While tools are running, clear the "Thinking…" placeholder
                    # if no real text has arrived yet.
                    if not msg.text:
                        text_slot.empty()
                elif event == "error":
                    msg.text += f"\n\n_Error: {payload.get('message', 'unknown')}_"
                    text_slot.markdown(msg.text)
        except httpx.HTTPError as e:
            msg.text = f"_Network error: {e}_"
            text_slot.markdown(msg.text)

        # If the run finished without any final text (only preface + tools),
        # don't leave the "Thinking…" placeholder around.
        if not msg.text:
            text_slot.empty()

        # The model sometimes emits the same answer both before AND after the
        # tool round-trip. If preface duplicates (or is contained in) the final
        # text, drop it so the bubble doesn't show the answer twice.
        if msg.preface and msg.text:
            pre = msg.preface.strip()
            txt = msg.text.strip()
            if pre and (pre == txt or pre in txt or txt in pre):
                msg.preface = ""
                preface_slot.empty()

    st.session_state.messages.append(msg)


def main() -> None:
    st.set_page_config(
        page_title="Aria · Smart Retail Assistant",
        page_icon="🛍️",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _init_state()
    _inject_css()
    _render_sidebar()

    # Empty state vs conversation. Welcome lives in an st.empty() placeholder
    # so we can explicitly clear it before streaming — otherwise Streamlit keeps
    # the previous run's cards on screen until the streaming script completes.
    welcome_slot = st.empty()
    if not st.session_state.messages and not st.session_state.pending_prompt:
        with welcome_slot.container():
            _render_welcome()
    else:
        welcome_slot.empty()
        for m in st.session_state.messages:
            with st.chat_message(m.role):
                if m.preface:
                    st.markdown(m.preface)
                if m.trace:
                    with st.expander("🔧 Agent trace"):
                        _render_trace(st, m.trace)
                if m.text:
                    st.markdown(m.text)

    # Pending prompt from suggestion card. The user message was already appended
    # in _set_prompt (and rendered above), so we only need to stream the response.
    pending = st.session_state.pending_prompt
    if pending:
        welcome_slot.empty()  # belt-and-braces clear before long-running stream
        st.session_state.pending_prompt = None
        st.session_state.is_streaming = True
        try:
            _stream_assistant_response(pending)
        finally:
            st.session_state.is_streaming = False
        # Rerun so the just-streamed bubble re-renders cleanly from
        # session_state, instead of leaving the ephemeral streaming bubble
        # next to a freshly-rendered duplicate on the next user submit.
        st.rerun()

    user_text = st.chat_input(
        "Ask about products, orders, or returns…",
        disabled=st.session_state.get("is_streaming", False),
    )
    if not user_text:
        return
    welcome_slot.empty()
    st.session_state.messages.append(ChatMessage(role="user", text=user_text))
    with st.chat_message("user"):
        st.markdown(user_text)
    st.session_state.is_streaming = True
    try:
        _stream_assistant_response(user_text)
    finally:
        st.session_state.is_streaming = False
    st.rerun()


if __name__ == "__main__":
    main()
