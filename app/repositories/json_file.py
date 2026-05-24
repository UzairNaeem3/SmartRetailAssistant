import json
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.domain.order import Order, ReturnRecord
from app.domain.product import Product

log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(s: str) -> set[str]:
    return set(_WORD_RE.findall(s.lower()))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _keyword_search(products: list[Product], query: str, limit: int) -> list[Product]:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    scored: list[tuple[float, Product]] = []
    for p in products:
        haystack = _tokenize(f"{p.name} {p.description}")
        overlap = len(q_tokens & haystack)
        if overlap == 0:
            continue
        name_overlap = len(q_tokens & _tokenize(p.name))
        scored.append((overlap + 2 * name_overlap, p))
    scored.sort(key=lambda t: (-t[0], t[1].name))
    return [p for _, p in scored[:limit]]


class JsonProductRepository:
    def __init__(self, path: str | Path, openai_api_key: str | None = None, embedding_model: str = "text-embedding-3-small"):
        with Path(path).open() as f:
            self._products = [Product(**p) for p in json.load(f)]
        self._by_id = {p.id: p for p in self._products}
        self._openai_api_key = openai_api_key
        self._embedding_model = embedding_model
        self._embeddings: list[list[float]] | None = None

        if openai_api_key:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=openai_api_key)
                texts = [f"{p.name}. {p.description}" for p in self._products]
                response = client.embeddings.create(model=embedding_model, input=texts)
                self._embeddings = [item.embedding for item in response.data]
                log.info("product_embeddings_ready", count=len(self._products))
            except Exception:
                log.warning("product_embeddings_failed, falling back to keyword search", exc_info=True)

    async def list_all(self) -> list[Product]:
        return list(self._products)

    async def get(self, product_id: str) -> Product | None:
        return self._by_id.get(product_id)

    async def search(self, query: str, limit: int = 5) -> list[Product]:
        if self._embeddings is None:
            return _keyword_search(self._products, query, limit)

        try:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=self._openai_api_key)
            response = await client.embeddings.create(model=self._embedding_model, input=[query])
            q_embedding = response.data[0].embedding
        except Exception:
            log.warning("query_embedding_failed, falling back to keyword search", exc_info=True)
            return _keyword_search(self._products, query, limit)

        scored = [
            (_cosine(q_embedding, emb), p)
            for emb, p in zip(self._embeddings, self._products)
        ]
        scored.sort(key=lambda t: -t[0])
        return [p for _, p in scored[:limit]]


class JsonOrderRepository:
    def __init__(self, path: str | Path):
        with Path(path).open() as f:
            self._orders = [Order(**o) for o in json.load(f)]
        self._by_id = {o.order_id: o for o in self._orders}

    async def list_all(self) -> list[Order]:
        return list(self._orders)

    async def get(self, order_id: str) -> Order | None:
        return self._by_id.get(order_id)


class InMemoryReturnRepository:
    def __init__(self) -> None:
        self._by_key: dict[str, ReturnRecord] = {}

    async def find_by_key(self, idempotency_key: str) -> ReturnRecord | None:
        return self._by_key.get(idempotency_key)

    async def insert(self, record: ReturnRecord) -> ReturnRecord:
        if record.idempotency_key in self._by_key:
            return self._by_key[record.idempotency_key]
        if not record.return_id:
            record = record.model_copy(update={"return_id": f"ret_{uuid.uuid4().hex[:12]}"})
        if not record.created_at:
            record = record.model_copy(
                update={"created_at": datetime.now(timezone.utc).isoformat()}
            )
        self._by_key[record.idempotency_key] = record
        return record
