"""Postgres-backed repositories.

Schema is created idempotently in `ensure_schema(pool)` called from the FastAPI
lifespan, and `seed_if_empty(pool, seeds_dir)` imports `seeds/*.json` on first boot.
"""

import asyncio
import json
import logging
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from app.domain.order import Order, OrderItem, ReturnRecord
from app.domain.product import Product

log = logging.getLogger(__name__)

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

_SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS products (
        id           TEXT PRIMARY KEY,
        name         TEXT NOT NULL,
        description  TEXT NOT NULL,
        price        NUMERIC(10, 2) NOT NULL,
        stock_count  INTEGER NOT NULL CHECK (stock_count >= 0),
        search_tsv   TSVECTOR
    )
    """,
    "CREATE INDEX IF NOT EXISTS products_search_tsv_idx ON products USING gin (search_tsv)",
    """
    CREATE OR REPLACE FUNCTION products_tsv_trigger() RETURNS trigger AS $$
    BEGIN
      NEW.search_tsv :=
        setweight(to_tsvector('english', coalesce(NEW.name, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(NEW.description, '')), 'B');
      RETURN NEW;
    END
    $$ LANGUAGE plpgsql
    """,
    """
    DROP TRIGGER IF EXISTS products_tsv_update ON products;
    CREATE TRIGGER products_tsv_update BEFORE INSERT OR UPDATE
    ON products FOR EACH ROW EXECUTE FUNCTION products_tsv_trigger()
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id       TEXT PRIMARY KEY,
        customer_name  TEXT NOT NULL,
        status         TEXT NOT NULL,
        items          JSONB NOT NULL,
        delivery_date  DATE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS returns (
        return_id        TEXT PRIMARY KEY,
        order_id         TEXT NOT NULL REFERENCES orders(order_id),
        reason           TEXT NOT NULL,
        idempotency_key  TEXT NOT NULL UNIQUE,
        refund_eta_days  INTEGER NOT NULL,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id          BIGSERIAL PRIMARY KEY,
        thread_id   TEXT,
        kind        TEXT NOT NULL,
        payload     JSONB NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS audit_log_thread_idx ON audit_log (thread_id, created_at DESC)",
]


async def ensure_schema(pool: AsyncConnectionPool) -> None:
    async with pool.connection() as conn, conn.cursor() as cur:
        for stmt in _SCHEMA_STATEMENTS:
            await cur.execute(sql.SQL(stmt))  # type: ignore[arg-type]
        await conn.commit()


async def seed_if_empty(pool: AsyncConnectionPool, seeds_dir: str | Path) -> None:
    seeds = Path(seeds_dir)
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT count(*) FROM products")
        row = await cur.fetchone()
        if row and row[0] == 0:
            for p in json.loads((seeds / "products.json").read_text()):
                await cur.execute(
                    "INSERT INTO products (id, name, description, price, stock_count) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (p["id"], p["name"], p["description"], p["price"], p["stock_count"]),
                )
        await cur.execute("SELECT count(*) FROM orders")
        row = await cur.fetchone()
        if row and row[0] == 0:
            for o in json.loads((seeds / "orders.json").read_text()):
                await cur.execute(
                    "INSERT INTO orders (order_id, customer_name, status, items, delivery_date) "
                    "VALUES (%s, %s, %s, %s::jsonb, %s)",
                    (
                        o["order_id"],
                        o["customer_name"],
                        o["status"],
                        json.dumps(o["items"]),
                        o.get("delivery_date"),
                    ),
                )
        await conn.commit()


class PostgresProductRepository:
    def __init__(self, pool: AsyncConnectionPool, openai_api_key: str | None = None, embedding_model: str = "text-embedding-3-small"):
        self._pool = pool
        self._openai_api_key = openai_api_key
        self._embedding_model = embedding_model
        self._embeddings: list[list[float]] | None = None
        self._embedded_products: list[Product] | None = None
        self._embed_lock = asyncio.Lock()

    async def _ensure_embeddings(self) -> bool:
        if self._embeddings is not None:
            return True
        async with self._embed_lock:
            if self._embeddings is not None:
                return True
            try:
                from openai import AsyncOpenAI
                products = await self.list_all()
                client = AsyncOpenAI(api_key=self._openai_api_key)
                texts = [f"{p.name}. {p.description}" for p in products]
                response = await client.embeddings.create(model=self._embedding_model, input=texts)
                self._embedded_products = products
                self._embeddings = [item.embedding for item in response.data]
                log.info("product_embeddings_ready", count=len(products))
                return True
            except Exception:
                log.warning("postgres_embeddings_failed, falling back to tsvector search", exc_info=True)
                return False

    async def list_all(self) -> list[Product]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, name, description, price, stock_count FROM products ORDER BY id"
            )
            rows = await cur.fetchall()
        return [
            Product(id=r[0], name=r[1], description=r[2], price=float(r[3]), stock_count=r[4])
            for r in rows
        ]

    async def get(self, product_id: str) -> Product | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, name, description, price, stock_count FROM products WHERE id = %s",
                (product_id,),
            )
            r = await cur.fetchone()
        if not r:
            return None
        return Product(id=r[0], name=r[1], description=r[2], price=float(r[3]), stock_count=r[4])

    async def search(self, query: str, limit: int = 5) -> list[Product]:
        if self._openai_api_key and await self._ensure_embeddings():
            try:
                from openai import AsyncOpenAI
                client = AsyncOpenAI(api_key=self._openai_api_key)
                response = await client.embeddings.create(model=self._embedding_model, input=[query])
                q_embedding = response.data[0].embedding
                scored = [
                    (_cosine(q_embedding, emb), p)
                    for emb, p in zip(self._embeddings, self._embedded_products)  # type: ignore[arg-type]
                ]
                scored.sort(key=lambda t: -t[0])
                return [p for _, p in scored[:limit]]
            except Exception:
                log.warning("postgres_query_embedding_failed, falling back to tsvector search", exc_info=True)

        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, name, description, price, stock_count,
                       ts_rank(search_tsv, websearch_to_tsquery('english', %s)) AS rank
                FROM products
                WHERE search_tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY rank DESC, name ASC
                LIMIT %s
                """,
                (query, query, limit),
            )
            rows = await cur.fetchall()
        return [
            Product(id=r[0], name=r[1], description=r[2], price=float(r[3]), stock_count=r[4])
            for r in rows
        ]


class PostgresOrderRepository:
    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    async def get(self, order_id: str) -> Order | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT order_id, customer_name, status, items, delivery_date "
                "FROM orders WHERE order_id = %s",
                (order_id,),
            )
            r = await cur.fetchone()
        if not r:
            return None
        items = [OrderItem(**i) for i in (r[3] if isinstance(r[3], list) else json.loads(r[3]))]
        return Order(
            order_id=r[0],
            customer_name=r[1],
            status=r[2],
            items=items,
            delivery_date=r[4],
        )

    async def list_all(self) -> list[Order]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT order_id, customer_name, status, items, delivery_date FROM orders"
            )
            rows = await cur.fetchall()
        out: list[Order] = []
        for r in rows:
            items = [
                OrderItem(**i) for i in (r[3] if isinstance(r[3], list) else json.loads(r[3]))
            ]
            out.append(
                Order(
                    order_id=r[0],
                    customer_name=r[1],
                    status=r[2],
                    items=items,
                    delivery_date=r[4],
                )
            )
        return out


class PostgresReturnRepository:
    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    async def find_by_key(self, idempotency_key: str) -> ReturnRecord | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT return_id, order_id, reason, idempotency_key, refund_eta_days, "
                "created_at FROM returns WHERE idempotency_key = %s",
                (idempotency_key,),
            )
            r = await cur.fetchone()
        if not r:
            return None
        return ReturnRecord(
            return_id=r[0],
            order_id=r[1],
            reason=r[2],
            idempotency_key=r[3],
            refund_eta_days=r[4],
            created_at=r[5].astimezone(timezone.utc).isoformat(),
        )

    async def insert(self, record: ReturnRecord) -> ReturnRecord:
        existing = await self.find_by_key(record.idempotency_key)
        if existing:
            return existing
        rid = record.return_id or f"ret_{uuid.uuid4().hex[:12]}"
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO returns (return_id, order_id, reason, idempotency_key, "
                "refund_eta_days) VALUES (%s, %s, %s, %s, %s) RETURNING created_at",
                (rid, record.order_id, record.reason, record.idempotency_key, record.refund_eta_days),
            )
            r = await cur.fetchone()
            await conn.commit()
        return record.model_copy(
            update={
                "return_id": rid,
                "created_at": r[0].astimezone(timezone.utc).isoformat() if r else datetime.now(timezone.utc).isoformat(),
            }
        )
