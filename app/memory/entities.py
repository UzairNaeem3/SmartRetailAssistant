from datetime import datetime, timezone

from pydantic import BaseModel, Field

from app.domain.product import ProductRef


class VerifiedOrder(BaseModel):
    order_id: str
    status: str
    fetched_at: str  # ISO 8601


class WorkingMemory(BaseModel):
    """Structured short-term entities injected into the system prompt every turn.

    Lives inside AgentState and is persisted by the LangGraph checkpointer.
    Surviving compaction is its whole job — even when the message history is
    summarised away, fields here remain.
    """

    last_order_id: str | None = None
    last_products: list[ProductRef] = Field(default_factory=list)
    verified_orders: dict[str, VerifiedOrder] = Field(default_factory=dict)
    pending_intent: str | None = None
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def record_order(self, order_id: str, status: str) -> "WorkingMemory":
        now = datetime.now(timezone.utc).isoformat()
        return self.model_copy(
            update={
                "last_order_id": order_id,
                "verified_orders": {
                    **self.verified_orders,
                    order_id: VerifiedOrder(order_id=order_id, status=status, fetched_at=now),
                },
                "updated_at": now,
            }
        )

    def record_products(self, products: list[ProductRef]) -> "WorkingMemory":
        return self.model_copy(
            update={
                "last_products": products[:10],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    def render_block(self) -> str:
        """Compact human-readable block embedded in the system prompt."""

        payload = self.model_dump(mode="json", exclude_none=True)
        return f"<working_memory>{payload}</working_memory>"
