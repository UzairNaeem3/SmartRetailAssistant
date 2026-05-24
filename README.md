# Smart Retail Assistant

An AI customer assistant for an online retail store, built with **FastAPI**, **LangGraph**, and **OpenAI**. The assistant (named **Aria**) can search the product catalog, look up orders, and initiate returns — with full conversation memory, context compaction, and streaming chat.

---

## Table of Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quick start](#quick-start)
  - [Mode 1 — JSON file backend (no database required)](#mode-1--json-file-backend-no-database-required)
  - [Mode 2 — PostgreSQL backend](#mode-2--postgresql-backend)
- [Running the Streamlit UI](#running-the-streamlit-ui)
- [API reference](#api-reference)
- [Configuration reference](#configuration-reference)
- [Seed data](#seed-data)
- [How the agent works](#how-the-agent-works)

---

## What it does

Aria handles three customer intents:

| Intent | How it works |
|---|---|
| **Browse / find products** | Semantic vector search over the catalog (`search_catalog` tool) |
| **Track an order** | Looks up order by ID, returns status, items, and delivery date (`get_order_details` tool) |
| **Return an order** | Validates the order is delivered, then creates an idempotent return record (`initiate_return` tool) |

Everything else is politely declined. The agent never fabricates product information, order statuses, or prices.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Streamlit UI  (streamlit_app.py)                       │
│   • SSE streaming chat  • session history sidebar       │
└───────────────────────┬─────────────────────────────────┘
                        │ HTTP / SSE
┌───────────────────────▼─────────────────────────────────┐
│  FastAPI  (main.py)                                     │
│   POST /v1/chat          – non-streaming chat           │
│   POST /v1/chat/stream   – SSE streaming chat           │
│   GET  /v1/sessions      – list / manage sessions       │
│   GET  /readyz           – health check                 │
└───────┬───────────────────────────────┬─────────────────┘
        │                               │
┌───────▼────────┐            ┌─────────▼─────────────────┐
│  LangGraph     │            │  Repositories             │
│  agent graph   │            │   JSON file  ──► seeds/   │
│   • agent node │            │   Postgres   ──► sra DB   │
│   • tools node │            └───────────────────────────┘
│   • compaction │
│  Checkpointer  │◄──── PostgreSQL (always, for state)
└───────┬────────┘
        │
┌───────▼────────┐   ┌────────────────┐
│  OpenAI API    │   │  Redis         │
│  (Responses)   │   │  (turn lock +  │
└────────────────┘   │   session TTL) │
                     └────────────────┘
```

**Key design decisions:**

- **Two data backends** — `json_file` reads flat JSON files on every request (zero infra, great for dev); `postgres` uses Postgres full-text search (`tsvector`) as a fallback and persists returns durably.
- **Semantic product search** — both backends embed all products with OpenAI `text-embedding-3-small` at startup and rank results by cosine similarity. Natural-language queries like "something to block out office noise" correctly surface noise-cancelling headphones. Each backend falls back gracefully (keyword overlap for JSON, `tsvector` for Postgres) if the embedding call fails.
- **LangGraph checkpointer** — conversation state is always checkpointed in Postgres regardless of which data backend is active.
- **Working memory** — a `WorkingMemory` struct (last products, verified orders, return IDs) is injected into the system prompt every turn and survives context compaction.
- **Idempotent returns** — `initiate_return` uses a deterministic idempotency key (`hash(thread_id, order_id, reason)`) so retrying the same request returns the same `ret_xxx` ID.
- **Context compaction** — when the message history exceeds `COMPACTION_THRESHOLD_TOKENS`, a summariser LLM call condenses old turns while keeping working memory intact.

---

## Project structure

```
SmartRetailAssistant/
├── main.py                   # FastAPI app factory + lifespan
├── streamlit_app.py          # Streamlit chat UI
├── pyproject.toml
├── .env                      # local secrets / config
│
├── seeds/
│   ├── products.json         # 11 seed products
│   └── orders.json           # 6 seed orders
│
└── app/
    ├── config.py             # Pydantic settings (reads .env)
    ├── logging.py            # structlog configuration
    │
    ├── agent/
    │   ├── graph.py          # LangGraph graph builder
    │   ├── nodes.py          # agent node, tool node, compaction node
    │   ├── state.py          # AgentState TypedDict
    │   └── checkpointer.py   # AsyncPostgresSaver setup
    │
    ├── api/
    │   ├── routes/
    │   │   ├── chat.py       # /v1/chat  (streaming + non-streaming)
    │   │   ├── sessions.py   # /v1/sessions  (list / get / delete)
    │   │   ├── health.py     # /healthz  /readyz
    │   │   └── catalog.py    # /v1/catalog  (debug only)
    │   ├── auth.py           # optional API key check
    │   ├── middleware.py     # request-id injection
    │   └── rate_limit.py     # Redis-backed rate limiting
    │
    ├── domain/
    │   ├── product.py        # Product, ProductRef models
    │   └── order.py          # Order, OrderItem, ReturnRecord models
    │
    ├── llm/
    │   ├── client.py         # OpenAI Responses API wrapper (with retry)
    │   └── prompts.py        # System prompt (IDENTITY / VOICE / TOOL POLICY / HARD POLICIES)
    │
    ├── memory/
    │   ├── entities.py       # WorkingMemory, VerifiedOrder
    │   ├── compaction.py     # Token counting + summariser
    │   └── redis_cache.py    # Redis helper (turn lock, session TTL)
    │
    ├── repositories/
    │   ├── base.py           # Protocol interfaces
    │   ├── json_file.py      # JSON file + in-memory return repo
    │   └── postgres.py       # Postgres repos + schema + seeding
    │
    └── tools/
        ├── schemas.py        # Tool schemas (Pydantic + OpenAI format)
        ├── runtime.py        # ToolContext, execute dispatcher
        ├── search_catalog.py
        ├── get_order_details.py
        └── initiate_return.py
```

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12+ | |
| [uv](https://docs.astral.sh/uv/) | Package manager — `pip install uv` |
| OpenAI API key | Needs access to `gpt-4.1` (or set `OPENAI_MODEL`) and `text-embedding-3-small` for semantic search |
| PostgreSQL 14+ | Required for state checkpointing (always). Also required for the `postgres` data backend. |
| Redis 6+ | Required for the turn lock and session cache. |

> **Minimum setup** (JSON file mode): PostgreSQL + Redis still needed for LangGraph state. Only the product/order data reads from JSON files.

---

## Quick start

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd SmartRetailAssistant
uv sync
```

### 2. Create the `.env` file

Copy the template and fill in your keys:

```bash
cp .env.example .env   # or create it manually — see Configuration reference below
```

Minimum required values:

```env
OPENAI_API_KEY=sk-...
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/sra
REDIS_URL=redis://localhost:6379/0
```

### 3. Create the Postgres database

```bash
psql -U postgres -c "CREATE DATABASE sra;"
```

---

### Mode 1 — JSON file backend (no database for product/order data)

This mode reads products and orders straight from `seeds/*.json`. Returns are stored in memory (lost on restart). Ideal for local development.

**Set in `.env`:**

```env
REPO_BACKEND=json_file
SEEDS_DIR=seeds
```

**Start the API server:**

```bash
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

That's it. The server will log `repos_ready backend=json_file` on startup and `product_embeddings_ready count=11` once the catalog is embedded.

---

### Mode 2 — PostgreSQL backend

This mode stores products, orders, and returns in Postgres. Returns are durable. Idempotency keys are enforced by a `UNIQUE` constraint. Product search uses OpenAI embeddings (cosine similarity), falling back to Postgres full-text search (`tsvector`) if the embedding call fails.

**Set in `.env`:**

```env
REPO_BACKEND=postgres
SEEDS_DIR=seeds
SEED_ON_BOOT=true        # auto-seeds products + orders on first run
```

**Start the API server:**

```bash
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

On first boot the server will:
1. Create all tables (`products`, `orders`, `returns`, `audit_log`) if they do not exist.
2. Create the FTS trigger (`search_tsv` column, GIN index) used as a search fallback.
3. Seed `seeds/products.json` and `seeds/orders.json` if those tables are empty.
4. Embed all products on the first `search_catalog` call and cache them in memory for the lifetime of the process.

The server will log `repos_ready backend=postgres` on startup.

**Verify the data was seeded:**

```bash
psql -U postgres -d sra -c "SELECT count(*) FROM products; SELECT count(*) FROM orders;"
# Should print 11 and 6
```

---

## Running the Streamlit UI

With the API server running, open a second terminal:

```bash
uv run streamlit run streamlit_app.py
```

Then open [http://localhost:8501](http://localhost:8501).

The UI connects to the API at `SRA_API_URL` (default `http://localhost:8000`). You can point it at a remote server by setting that variable:

```bash
SRA_API_URL=https://my-server.example.com uv run streamlit run streamlit_app.py
```

**Features:**
- Streaming responses with a live agent trace panel (tool calls + results)
- Session history sidebar grouped by Today / Yesterday / Previous 7 days
- Suggested prompts on the welcome screen
- Page-refresh-safe: `thread_id` is persisted in the URL query string (`?tid=...`)

---

## API reference

All endpoints are under `http://localhost:8000`.

### `POST /v1/chat`

Non-streaming chat. Returns the full reply + tool audit trail.

```bash
curl -s -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Show me wireless products", "thread_id": "my-session-1"}'
```

**Request body:**

| Field | Type | Description |
|---|---|---|
| `message` | string (required) | The user message |
| `thread_id` | string (optional) | Reuse an existing conversation. Auto-generated if omitted. |

**Response:**

```json
{
  "thread_id": "my-session-1",
  "reply": "We have two wireless products: ...",
  "step_count": 2,
  "last_response_id": "resp_...",
  "tool_audit": [...]
}
```

---

### `POST /v1/chat/stream`

Streaming chat over SSE. Each event has `event:` and `data:` fields.

```bash
curl -s -N -X POST http://localhost:8000/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{"message": "Where is order ORD-12345?", "thread_id": "my-session-1"}'
```

**Event types:**

| Event | Payload | Description |
|---|---|---|
| `ready` | `{"thread_id": "..."}` | Stream open, thread ID confirmed |
| `tool_call` | `{"call_id", "name", "arguments"}` | Agent is calling a tool |
| `tool_result` | `{"call_id", "output"}` | Tool returned a result |
| `message` | `{"text": "..."}` | Assistant text chunk |
| `compaction` | `{"dropped", "summary_chars"}` | Context was compacted |
| `done` | `{"thread_id": "..."}` | Turn complete |
| `error` | `{"message": "..."}` | Something went wrong |

---

### `GET /v1/sessions`

List recent conversations.

```bash
curl http://localhost:8000/v1/sessions
```

---

### `GET /v1/sessions/{thread_id}`

Get session state (working memory, summary, message count).

---

### `DELETE /v1/sessions/{thread_id}`

Delete a session (removes checkpoints + Redis cache).

---

### `GET /readyz`

Health check. Returns status of Redis, Postgres, and the LangGraph graph.

```bash
curl http://localhost:8000/readyz
# {"status":"ok","checks":{"redis":"ok","postgres":"ok","graph":"ok"}}
```

---

## Configuration reference

All settings live in `.env` and are loaded by `app/config.py`.

```env
# ── Required ──────────────────────────────────────────────────────────────
OPENAI_API_KEY=sk-...

# ── Infrastructure ─────────────────────────────────────────────────────────
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/sra
REDIS_URL=redis://localhost:6379/0

# ── LLM ────────────────────────────────────────────────────────────────────
OPENAI_MODEL=gpt-4.1                        # main agent model
OPENAI_SUMMARIZER_MODEL=gpt-4.1            # compaction summariser model
OPENAI_EMBEDDING_MODEL=text-embedding-3-small  # product catalog semantic search
OPENAI_REQUEST_TIMEOUT_S=60
OPENAI_TEMPERATURE=0.2
OPENAI_SUMMARIZER_TEMPERATURE=0.0

# ── Data backend ───────────────────────────────────────────────────────────
REPO_BACKEND=json_file               # json_file | postgres
SEEDS_DIR=seeds                      # path to seeds/ directory
SEED_ON_BOOT=true                    # auto-seed postgres on first run

# ── Memory / context compaction ────────────────────────────────────────────
COMPACTION_THRESHOLD_TOKENS=24000    # compact when history exceeds this
KEEP_LAST_K_TURNS=4                  # keep last N turns verbatim after compact
MAX_GRAPH_STEPS=12                   # max tool round-trips per turn

# ── API / security ─────────────────────────────────────────────────────────
API_KEY=                             # leave blank to disable auth
CORS_ORIGINS=*
RATE_LIMIT_PER_MINUTE=60
DEBUG_ENDPOINTS=false                # set true to enable /v1/catalog

# ── Session ────────────────────────────────────────────────────────────────
SESSION_CACHE_TTL_S=3600
TURN_LOCK_TTL_MS=30000

# ── Streamlit UI ───────────────────────────────────────────────────────────
SRA_API_URL=http://localhost:8000
SRA_API_KEY=                         # must match API_KEY above if set
```

---

## Seed data

### Products (`seeds/products.json`) — 11 items

| ID | Name | Price | Stock |
|---|---|---|---|
| p_001 | Wireless Ergonomic Mouse | $29.99 | 150 |
| p_002 | Mechanical Keyboard | $89.50 | 45 |
| p_003 | Noise Cancelling Headphones | $199.99 | 80 |
| p_004 | USB-C Hub | $45.00 | 210 |
| p_005 | 27-inch 4K Monitor | $349.99 | 25 |
| p_006 | Adjustable Laptop Stand | $35.99 | 110 |
| p_007 | Webcam 1080p | $49.99 | 65 |
| p_008 | Desk Pad | $19.99 | 300 |
| p_009 | Wireless Charging Pad | $24.50 | 85 |
| p_010 | External SSD 1TB | $129.99 | 40 |
| p_011 | Cable Management Kit | $15.99 | 180 |

### Orders (`seeds/orders.json`) — 6 items

| Order ID | Customer | Status | Delivery |
|---|---|---|---|
| ORD-12345 | Alice Smith | delivered | 2026-02-25 |
| ORD-999 | Bob Jones | processing | — |
| ORD-45678 | Charlie Brown | shipped | 2026-03-05 |
| ORD-11122 | Diana Prince | delivered | 2026-03-01 |
| ORD-33344 | Evan Wright | processing | — |
| ORD-55566 | Fiona Gallagher | delivered | 2026-02-18 |

---

## How the agent works

Each chat turn runs through a three-node LangGraph loop:

```
user message
     │
     ▼
┌──────────┐    function calls?    ┌───────────┐
│  agent   │ ─────── yes ────────► │   tools   │
│  node    │ ◄─── tool outputs ─── │   node    │
└────┬─────┘                       └─────┬─────┘
     │ no more calls                     │
     │                           ┌───────▼──────────┐
     │                           │  compaction node │
     │                           │  (if over budget)│
     │                           └───────┬──────────┘
     │                                   │
     └───────── final message ◄──────────┘
```

**Working memory** (`app/memory/entities.py`) persists across turns:
- `last_products` — results of the most recent `search_catalog` call
- `verified_orders` — every order looked up this session, with status and fetch time
- `last_order_id` — the most recently mentioned order (for resolving "that order", "the first one")
- `pending_intent` — optional carry-forward intent

**Compaction** (`app/memory/compaction.py`) fires when the token budget is exceeded. It summarises old turns into a text block, drops the raw messages, and re-injects the summary as context. Working memory is never compacted away.

**Idempotency** for returns: the key is `sha256(thread_id + order_id + reason)`. If the same key already exists in the `returns` table (or in-memory map for the JSON backend), the existing record is returned without creating a duplicate.
